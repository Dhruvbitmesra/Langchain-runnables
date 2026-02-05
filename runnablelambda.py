from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableLambda, RunnablePassthrough, RunnableParallel

prompt = PromptTemplate(
    template='Write a joke about {topic}',
    input_variables=['topic']
)

model = ChatOpenAI()

parser = StrOutputParser()

def word_count(text):
    return len(text.split())


joke_gen_chain=RunnableSequence(prompt,model,parser)

parallel_chain=RunnableParallel({
        'joke':RunnablePassthrough(),
        'Word_count':RunnableLambda(word_count)
}
)

final_chain=RunnableSequence(joke_gen_chain,parallel_chain)

print(final_chain.invoke({'topic':'AI'}))
