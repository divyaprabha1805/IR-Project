"""
Online fallback retrieval using DuckDuckGo Search.
Triggered only when local FAISS similarity score < ONLINE_FALLBACK_THRESHOLD.
No API key required.
"""

def search_online(query: str, max_results: int = 5) -> list[dict]:
    """
    Searches DuckDuckGo for news articles related to the query.
    
    Args:
        query: OCR headline + keywords from the newspaper image
        max_results: number of results to return
    
    Returns:
        List of article dicts compatible with the local retriever format.
        Each has 'retrieval_source' = "online".
    """
    try:
        from duckduckgo_search import DDGS
        
        search_query = f"{query} newspaper article historical event"
        results_raw = DDGS().text(search_query, max_results=max_results)
        
        articles = []
        for r in (results_raw or []):
            articles.append({
                "id": f"online_{len(articles)}",
                "headline": r.get("title", "Unknown Headline"),
                "content": r.get("body", ""),
                "summary": r.get("body", "")[:200] if r.get("body") else "",
                "source": "Online (DuckDuckGo)",
                "url": r.get("href", "#"),
                "date": "Recent",
                "keywords": "",
                "similarity_score": 0.0,      # online results have no FAISS score
                "retrieval_source": "online",
            })
        return articles
        
    except ImportError:
        return []
    except Exception as e:
        print(f"[OnlineRetriever] Search failed: {e}")
        return []


def hybrid_retrieve(
    query: str,
    local_results: list[dict],
    needs_fallback: bool,
    max_online: int = 3,
) -> list[dict]:
    """
    Merges local and online results based on the hybrid retrieval strategy.
    
    Strategy:
        similarity >= threshold → return local only
        similarity <  threshold → return local first, then online results appended
    
    Returns:
        Combined results list, local first, online second.
    """
    if not needs_fallback:
        return local_results

    online = search_online(query, max_results=max_online)
    return local_results + online
