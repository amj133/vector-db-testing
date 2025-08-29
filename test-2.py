from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# This loads any secret keys or configuration settings from a hidden file.
load_dotenv()

# embedding models to leverage - UPDATED TO HUGGINGFACE

# import vector database

# read a text file called "companypolicies.txt" that contains company policies.
loader = TextLoader("companypolicies.txt")
data = loader.load()

# The document gets chopped up into small 100-character pieces with 20 characters 
# of overlap between pieces. This helps ensure important information doesn't get 
# cut off at awkward places.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    length_function=len,
)
chunks = text_splitter.split_documents(data)

num_of_chunks = len(chunks)

# embed document
# This uses an AI model to convert each piece of text into a list of numbers that 
# # represent the meaning of that text. Similar meanings will have similar numbers.
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# create an ID list that will be used to assign each chunk a unique identifier
# + embeds the chunks
# + store them in db
ids = [str(i) for i in range(0, len(chunks))]
vectordb = Chroma.from_documents(chunks, embedding, ids=ids)

# print some chunks which are embedded in db, but converted to text when printed
for i in range(3):
    print(vectordb._collection.get(ids=str(i)))

# Function to search for similar chunks
# advanced search with scores
def search_with_scores(question, k=3):
    results_with_scores = vectordb.similarity_search_with_score(question, k=k)
    
    print(f"Question: {question}")
    for i, (chunk, score) in enumerate(results_with_scores, 1):
        # Lower scores = MORE similar
        # similarity score is a distance metric - specifically measuring how "far apart" 
        # the vectors are in the mathematical space
        print(f"\n--- Result {i} (Similarity Score: {score:.3f}) ---")
        print(chunk.page_content)

search_with_scores("Is it OK to drink at work?", k=3)
