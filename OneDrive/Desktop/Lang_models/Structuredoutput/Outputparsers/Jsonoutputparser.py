from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import  JsonOutputParser
load_dotenv()
import os

model=HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    task="text-generation",
    max_new_tokens=512,
    temperature=0.7,
    huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY")  # Load from .env
)

chat = ChatHuggingFace(llm=model)

parser = JsonOutputParser()

template1=PromptTemplate(
    template="Write a detailed report on {topic}  \n {format_instruction} ",
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain= template1 | chat | parser 

response=chain.invoke({"topic":"Aliens"})

print(response)