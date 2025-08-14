from dotenv import load_dotenv
load_dotenv()

# loading document
from langchain_community.document_loaders import TextLoader

# chunking document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# embedding models to leverage
from ibm_watsonx_ai.metanames import EmbedTextParamsMetaNames
from langchain_ibm import WatsonxEmbeddings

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

# embed document
embed_params = {
    EmbedTextParamsMetaNames.TRUNCATE_INPUT_TOKENS: 3,
    EmbedTextParamsMetaNames.RETURN_OPTIONS: {"input_text": True},
}

watsonx_embedding = WatsonxEmbeddings(
    model_id="ibm/slate-125m-english-rtrvr",
    url="https://us-south.ml.cloud.ibm.com",
    project_id="skills-network",
    params=embed_params,
)

# create an ID list that will be used to assign each chunk a unique identifier
ids = [str(i) for i in range(0, len(chunks))]

vectordb = Chroma.from_documents(chunks, watsonx_embedding, ids=ids)

# print some chunks which are embedded in db, but converted to text when printed
for i in range(3):
    print(vectordb._collection.get(ids=str(i)))
