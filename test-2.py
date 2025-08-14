from dotenv import load_dotenv
load_dotenv()

# loading document
from langchain_community.document_loaders import TextLoader

# chunking document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# embedding models to leverage - UPDATED TO HUGGINGFACE
from langchain.embeddings import HuggingFaceEmbeddings

# import vector database
from langchain_community.vectorstores import Chroma

# load document
loader = TextLoader("companypolicies.txt")
data = loader.load()

# chunk document
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    length_function=len,
)

chunks = text_splitter.split_documents(data)

num_of_chunks = len(chunks)

# embed document - REPLACED WATSONX WITH HUGGINGFACE
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# create an ID list that will be used to assign each chunk a unique identifier
ids = [str(i) for i in range(0, len(chunks))]

# UPDATED TO USE NEW EMBEDDING VARIABLE
vectordb = Chroma.from_documents(chunks, embedding, ids=ids)

# print some chunks which are embedded in db, but converted to text when printed
for i in range(3):
    print(vectordb._collection.get(ids=str(i)))
