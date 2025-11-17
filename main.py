from faker import Faker
import pandas as pd
import os
import faiss
from sentence_transformers import SentenceTransformer
from ctransformers import AutoModelForCausalLM
import csv
from datetime import datetime

# Initialize a single, global Faker instance
fake = Faker()

def generate_synthetic_data(schema: dict, num_rows: int = 50) -> pd.DataFrame:
    """
    Generates a DataFrame of synthetic data based on a defined schema.
    """
    data = {}
    for col_name, col_type in schema.items():
        col_data = []
        if isinstance(col_type, list):
            col_data = [fake.random_element(elements=col_type) for _ in range(num_rows)]
        elif isinstance(col_type, str):
            if hasattr(fake, col_type):
                provider = getattr(fake, col_type)
                col_data = [provider() for _ in range(num_rows)]
            else:
                print(f"Warning: Unknown type '{col_type}'. Defaulting to 'fake.word()'.")
                col_data = [fake.word() for _ in range(num_rows)]
        data[col_name] = col_data
    return pd.DataFrame(data)

def create_knowledge_base(schema, num_rows):
    """
    Generates synthetic data and saves it to a knowledge base file in CSV format.
    """
    print("Generating synthetic data...")
    df = generate_synthetic_data(schema, num_rows)
    
    # Save to a text file in CSV format
    df.to_csv('knowledge_base.txt', index=False)
    print("Knowledge base created successfully in CSV format.")

def log_chat(query, answer, context):
    """
    Logs the chat interaction to a CSV file.
    """
    log_file = 'chat_log.csv'
    file_exists = os.path.isfile(log_file)
    
    with open(log_file, 'a', newline='') as csvfile:
        fieldnames = ['timestamp', 'query', 'answer', 'context', 'fulfilled']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
            
        fulfilled = "I'm sorry, I don't have that information." not in answer
        
        writer.writerow({
            'timestamp': datetime.now().isoformat(),
            'query': query,
            'answer': answer,
            'context': context,
            'fulfilled': fulfilled
        })

def answer_analytical_query(query: str, df: pd.DataFrame) -> str | None:
    """
    Analyzes a user's query to see if it's an analytical question that can be answered with pandas.
    """
    query = query.lower()
    
    # --- Query for the number of projects ---
    if "how many" in query and "projects" in query:
        if "active" in query:
            count = df[df['Status'] == 'Active'].shape[0]
            return f"There are {count} active projects."
        elif "planned" in query:
            count = df[df['Status'] == 'Planned'].shape[0]
            return f"There are {count} planned projects."
        elif "paused" in query:
            count = df[df['Status'] == 'Paused'].shape[0]
            return f"There are {count} paused projects."
        elif "complete" in query:
            count = df[df['Status'] == 'Complete'].shape[0]
            return f"There are {count} complete projects."
            
    # --- Query for a list of projects ---
    if "which projects" in query or "list all" in query:
        if "active" in query:
            projects = df[df['Status'] == 'Active']['Project Name'].tolist()
            return f"The active projects are: {', '.join(projects)}"
        elif "planned" in query:
            projects = df[df['Status'] == 'Planned']['Project Name'].tolist()
            return f"The planned projects are: {', '.join(projects)}"
        elif "paused" in query:
            projects = df[df['Status'] == 'Paused']['Project Name'].tolist()
            return f"The paused projects are: {', '.join(projects)}"
        elif "complete" in query:
            projects = df[df['Status'] == 'Complete']['Project Name'].tolist()
            return f"The complete projects are: {', '.join(projects)}"

    return None

def main():
    """
    Main function to run the chatbot.
    """
    # --- Data Generation ---
    my_schema = {
        'Project Name': 'company',
        'Owner': 'name',
        'Status': ['Active', 'Planned', 'Paused', 'Complete'],
        'Priority': ['P1', 'P2', 'P3'],
        'Start Date': 'date'
    }
    create_knowledge_base(my_schema, num_rows=100)

    # --- RAG Setup & Data Loading ---
    print("Loading knowledge base...")
    try:
        df = pd.read_csv('knowledge_base.txt')
        knowledge_base = df.to_string(index=False).split('\n')
    except FileNotFoundError:
        print("Error: knowledge_base.txt not found. Please run the data generation step.")
        return

    print("Loading embedding model (all-MiniLM-L6-v2)...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    print("Creating embeddings...")
    embeddings = embedding_model.encode(knowledge_base, show_progress_bar=True)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    print("RAG index is built and ready.")

    def find_relevant_info(query, k=2):
        query_embedding = embedding_model.encode([query])
        distances, indices = index.search(query_embedding, k)
        return [knowledge_base[i] for i in indices[0]]

    # --- Chatbot Setup ---
    print("Loading local LLM...")
    # Use ctransformers to load a local model
    # This will download the model from Hugging Face Hub if not already cached
    llm = AutoModelForCausalLM.from_pretrained(
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        model_file="tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    )

    def get_local_llm_response(query, context):
        # Create a prompt for the local LLM
        prompt = f"""
        <|im_start|>system
        You are a helpful project assistant.
        Answer the user's question based *only* on the following context.
        If the context doesn't have the answer, say "I'm sorry, I don't have that information."<|im_end|>
        <|im_start|>user
        CONTEXT:
        ---
        {context}
        ---

        QUESTION:
        {query}<|im_end|>
        <|im_start|>assistant
        """
        
        # Generate the response
        response = llm(prompt, max_new_tokens=256, temperature=0.1)
        return response

    # --- Chat Loop ---
    print("\n--- Project Chatbot Ready (type 'exit' to quit) ---")
    while True:
        user_query = input("\nYou: ")
        if user_query.lower() == 'exit':
            break

        # Try to answer with the analytical function first
        analytical_answer = answer_analytical_query(user_query, df)
        
        if analytical_answer:
            answer = analytical_answer
            context_str = "N/A (answered by analytical function)"
        else:
            # Fallback to the RAG + LLM approach
            relevant_context = find_relevant_info(user_query)
            context_str = "\n".join(relevant_context)
            answer = get_local_llm_response(user_query, context_str)
        
        print(f"\nAssistant: {answer}")
        
        log_chat(user_query, answer, context_str)

if __name__ == "__main__":
    main()
