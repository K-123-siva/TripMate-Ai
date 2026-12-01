from tavily import TavilyClient
import os
from dotenv import load_dotenv
load_dotenv()
client=TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

def tavily_search(query):
    response=client.search(
        query=query,
        max_results=5
    )
    results=[]

    for i,r in enumerate(response["results"],1):
        title=r.get('title','unknown')
        url=r.get('url','')
        script=r.get('content','').strip()

        if len(script)>300:
            script=script[:500].rsplit(' ',1)[0]+'...'
        results.append(f"{i}. {title}\n{url}\n{script}\n")
    return "\n".join(results)