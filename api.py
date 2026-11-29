"""API REST exposant le workflow de qualification."""
from fastapi import FastAPI

import graph

app = FastAPI(title="LeadGenius API")


@app.post("/new_thread")
def read_request(message: str, thread_id: str = "default"):
    """Analyse un message ; réutiliser le même thread_id conserve le contexte de conversation."""
    ai_response = graph.run_with_context(message, thread_id=thread_id)
    
    # Format clarification questions if any
    res = ""
    questions = ai_response.get("clarification_questions") or []
    if ai_response.get("blocked"):
        res = ai_response.get("block_message", "")
    elif questions:
        for question in questions:
            res += question + "\n"
    else:
        res = ai_response.get("relevance_reason", "")

    return {
        "ai_response": res,
        "relevance": ai_response.get("relevance"),
        "relevance_reason": ai_response.get("relevance_reason"),
        "raw_data": {
            "is_safe": ai_response.get("is_safe"),
            "security_reason": ai_response.get("security_reason"),
            "maturity_score": ai_response.get("maturity_score"),
            "business_potential": ai_response.get("business_potential"),
            "urgency": ai_response.get("urgency"),
            "scoring_justification": ai_response.get("scoring_justification"),
            "missing_info": ai_response.get("missing_info"),
            "clarification_questions": ai_response.get("clarification_questions"),
            "suggested_reformulation": ai_response.get("suggested_reformulation"),
            "blocked": ai_response.get("blocked"),
            "block_message": ai_response.get("block_message")
        }
    }
