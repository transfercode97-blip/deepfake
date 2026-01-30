from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List
import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

# =========================
# Output Schema
# =========================

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: List[str]
    tools_used: List[str]

# =========================
# Deepfake Check
# =========================

def grayscale_deepfake_check(image_path: str) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        return {"error": "Invalid image path"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_var = np.var(lbp)

    score = sum([
        lap_var < 80,
        edge_density < 0.03,
        lbp_var < 20
    ])

    verdict = "Likely Deepfake" if score >= 2 else "Likely Real"

    return {
        "laplacian_variance": round(lap_var, 2),
        "edge_density": round(edge_density, 4),
        "lbp_variance": round(lbp_var, 2),
        "verdict": verdict
    }

# =========================
# LLM
# =========================

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_template("""
You are a research assistant.

User query: {query}

If an image path is provided, analyze it.
Otherwise, answer normally.

Return ONLY valid JSON:
{format_instructions}
""").partial(format_instructions=parser.get_format_instructions())

# =========================
# RUN
# =========================

query = input("Enter query (or image path): ")

if query.lower().endswith((".png", ".jpg", ".jpeg")):
    result = grayscale_deepfake_check(query)
    print(result)
else:
    chain = prompt | llm
    response = chain.invoke({"query": query})
    parsed = parser.parse(response.content)
    print(parsed)
