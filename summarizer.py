from func_to_web import run
from tavily import TavilyClient
import litellm

# Make sure you define the TAVILY_API_KEY
# On Linux / Unix: export TAVILY_API_KEY="api key"
# On Windows Powershell: $env:TAVILY_API_KEY="api key"
tavily_client = TavilyClient()


def fetch_url_content(url: str) -> str:
    """
    Args:
        url: url to fetch

    Returns:
        str: markdown content of the url.
    """
    response = tavily_client.extract(urls=[url])
    return response['results'][0]['raw_content']


def summarize_url(url: str) -> str:
    """
    Summarizes a webpage in the language it is written.
    """
    try:
        content = fetch_url_content(url)
    except Exception as e:
        print(e)
        return 'Unable to fetch URL content'

    # Make sure you define the GROQ_API_KEY before running the script
    response = litellm.completion(
        model='groq/openai/gpt-oss-20b',
        messages=[
            {
                'role': 'user',
                'content': f'Summarize this article in the language it is written: <text>{content}</text>'
            }
        ],
    )
    return response.choices[0].message.content


if __name__ == '__main__':
    run(summarize_url, port=8080)
