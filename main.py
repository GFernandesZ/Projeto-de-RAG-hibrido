import json
import os
import lancedb
from sentence_transformers import SentenceTransformer
from agno.agent import Agent
from agno.models.openrouter import OpenRouter

# --- Configuração do modelo ---
# A chave NUNCA deve ficar escrita no código. Defina no terminal antes de rodar:
#   export OPENROUTER_API_KEY="sua-chave-aqui"   (Linux/Mac)
#   setx OPENROUTER_API_KEY "sua-chave-aqui"     (Windows)
API_KEY = "COLA A CHAVE AQUI <-------------------------------------------------------------------------------------"
MODEL_ID = "google/gemini-2.5-flash"

# --- Conexão com o vector store já existente (gerado pelo grupo) ---
_modelo_embedding = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
_db = lancedb.connect(".lancedb_local")
_table = _db.open_table("relatorio_abono_hibrido")

def buscar_contexto(pergunta: str, top_k: int = 5) -> str:
    """Busca os trechos mais relevantes nos relatórios usando RAG Híbrido (Vetorial + BM25)."""
    # Gera o vetor usando o modelo local sentence-transformers
    vetor = _modelo_embedding.encode(pergunta).tolist()

    # SINTAXE CORRETA DE HÍBRIDO NO LANCEDB:
    # query_type="hybrid" entra no próprio .search(), e o vetor/texto são passados
    # via .vector(...) e .text(...). O LanceDB roda a busca vetorial e a busca FTS (BM25)
    # em paralelo e combina os resultados com o reranker padrão (RRF - Reciprocal Rank Fusion).
    resultados = (
        _table.search(query_type="hybrid")
        .vector(vetor)
        .text(pergunta)
        .limit(top_k)
        .to_list()
    )

    trechos = []
    for r in resultados:
        meta = json.loads(r["meta_data"])
        trechos.append(f"[Fonte: {meta['fonte']}, pag. {meta['pagina']}]\n{r['content']}")

    return "\n\n".join(trechos)

# --- Agente Avaliador RAG ---
agent = Agent(
    name="Avaliador RAG",
    model=OpenRouter(id=MODEL_ID, api_key=API_KEY),
    tools=[buscar_contexto],
    instructions=[
        "Responda sempre em português.",
        "Sempre use a ferramenta buscar_contexto para encontrar trechos relevantes antes de responder.",
        "Cite a fonte e a pagina de onde tirou a informacao.",
        "Se nao encontrar nada relevante nos trechos, diga isso claramente, nao invente.",
    ],
    markdown=True,
)

if __name__ == "__main__":
    print("--- Agente Conectado ao LanceDB Iniciado ---")
    agent.cli_app()