from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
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

template1=PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=['topic']
)

template2=PromptTemplate(
    template="Write a 5 pointer summary on  {text}",
    input_variables=['text']
)

parser=StrOutputParser()

chain= template1 | chat | parser | template2 | chat | parser

result =chain.invoke({"topic":"Milkyway Galaxy"})
print(result) # no need of using result.content here