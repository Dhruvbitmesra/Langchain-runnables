from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence

load_dotenv()


llm = HuggingFaceEndpoint(
    model="HuggingFaceH4/zephyr-7b-beta",
    provider="hf-inference",
    task="text-generation",
    max_new_tokens=200
)



prompt=PromptTemplate(
    template='write a joke about {topic}',
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template='explain the following joke{text}',
    input_variables=['text']
)

parser=StrOutputParser()

chain=RunnableSequence(prompt,llm,parser,prompt2,llm,parser)

print(chain.invoke({'topic':'Ai'}))