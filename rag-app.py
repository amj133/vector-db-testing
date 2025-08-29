from dotenv import load_dotenv
load_dotenv()

# loading documents from directory
from langchain_community.document_loaders import DirectoryLoader, TextLoader
import os

# chunking document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# embedding models to leverage - UPDATED TO HUGGINGFACE
from langchain.embeddings import HuggingFaceEmbeddings

# import vector database
from langchain_community.vectorstores import Chroma

def setup_vectordb():
    """Set up the vector database with all documents from the documents directory"""
    documents_dir = "documents"
    
    # Check if documents directory exists
    if not os.path.exists(documents_dir):
        print(f"❌ Error: '{documents_dir}' directory not found!")
        print(f"Please create a '{documents_dir}' directory and add your text files there.")
        return None
    
    # Check if directory has any .txt files
    txt_files = [f for f in os.listdir(documents_dir) if f.endswith('.txt')]
    if not txt_files:
        print(f"❌ Error: No .txt files found in '{documents_dir}' directory!")
        print(f"Please add some .txt files to the '{documents_dir}' directory.")
        return None
    
    print(f"\033[36mLoading documents from '{documents_dir}' directory...\033[0m")  # Blue-grey
    print(f"\033[36mFound {len(txt_files)} text files: {', '.join(txt_files)}\033[0m")  # Blue-grey
    
    # Load all .txt files from the documents directory
    loader = DirectoryLoader(documents_dir, glob="*.txt", loader_cls=TextLoader)
    data = loader.load()
    
    print(f"\033[36mLoaded {len(data)} documents\033[0m")  # Blue-grey
    
    # Debug: Show which files were actually loaded
    for i, doc in enumerate(data):
        source = doc.metadata.get('source', 'Unknown')
        content_preview = doc.page_content[:100].replace('\n', ' ')
        print(f"\033[36m  Document {i+1}: {source}\033[0m")  # Blue-grey
        print(f"\033[36m    Preview: {content_preview}...\033[0m")  # Blue-grey
        print()

    # chunk documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        length_function=len,
    )

    chunks = text_splitter.split_documents(data)
    print(f"Documents split into {len(chunks)} chunks")

    # embed documents - REPLACED WATSONX WITH HUGGINGFACE
    print("Creating embeddings... (this may take a moment)")
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # create an ID list that will be used to assign each chunk a unique identifier
    ids = [str(i) for i in range(0, len(chunks))]

    # UPDATED TO USE NEW EMBEDDING VARIABLE
    vectordb = Chroma.from_documents(chunks, embedding, ids=ids)
    
    print("Vector database created successfully!\n")
    return vectordb

def search_policies(vectordb, question, k=3):
    """Search the vector database for chunks similar to the question"""
    results_with_scores = vectordb.similarity_search_with_score(question, k=k)
    return results_with_scores

def display_results(question, results):
    """Display search results in a nice format"""
    print(f"\n{'='*60}")
    print(f"\033[93mQUESTION: {question}\033[0m")  # Yellow
    print(f"{'='*60}")
    
    if not results:
        print("No results found.")
        return
    
    for i, (chunk, distance_score) in enumerate(results, 1):
        print(f"\n\033[92m--- RESULT {i} ---\033[0m")  # Green
        print(f"Distance Score: {distance_score:.3f} (lower = more similar)")
        print(f"Content: {chunk.page_content}")
        print("-" * 40)

def get_user_input():
    """Get question and k value from user"""
    print("\n" + "="*60)
    question = input("\033[33mEnter your question about the documents: \033[0m").strip()  # Softer yellow
    
    if not question:
        return None, None
    
    while True:
        try:
            k = input("How many similar results do you want? (default=3): ").strip()
            if not k:
                k = 3
            else:
                k = int(k)
            
            if k <= 0:
                print("Please enter a positive number.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    return question, k

def main():
    """Main application loop"""
    print("🔍 Document Search System")
    print("="*60)
    
    # Set up the vector database
    try:
        vectordb = setup_vectordb()
        if vectordb is None:
            return
    except Exception as e:
        print(f"❌ Error setting up the system: {e}")
        return
    
    print("✅ System ready! You can now search all documents.")
    print("Type 'quit', 'exit', or press Ctrl+C to stop.\n")
    
    # Main interaction loop
    while True:
        try:
            question, k = get_user_input()
            
            if not question:
                print("Please enter a question.")
                continue
            
            # Check for exit commands
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            # Search and display results
            print(f"\nSearching for '{question}'...")
            results = search_policies(vectordb, question, k)
            display_results(question, results)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ An error occurred: {e}")
            print("Please try again.")

if __name__ == "__main__":
    main()
