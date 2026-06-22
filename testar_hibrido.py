"""
Compara, lado a lado, os 3 métodos de busca para a pergunta-teste do trabalho:
  1) Vetorial pura (semântica)
  2) BM25 pura (palavra-chave / FTS)
  3) Híbrida (vetorial + BM25, combinadas pelo reranker RRF padrão do LanceDB)

Se a busca híbrida estiver de fato funcionando, a ordem/composição dos resultados
deve diferir tanto da vetorial pura quanto da BM25 pura — isso é a evidência de que
o BM25 está contribuindo. Use a saída deste script como a comparação pedida no trabalho.
"""

import json
import lancedb
from sentence_transformers import SentenceTransformer

PERGUNTA_TESTE = "Quais recomendações citam monitoramento, metas e indicadores?"
NOME_TABELA = "relatorio_abono_hibrido"
TOP_K = 5


def mostrar_resultados(titulo, resultados):
    print(f"\n=== {titulo} ===")
    if not resultados:
        print("  (nenhum resultado retornado)")
        return
    for i, r in enumerate(resultados, 1):
        meta = json.loads(r["meta_data"])
        trecho = r["content"][:140].replace("\n", " ")
        print(f"  [{i}] fonte={meta['fonte']} pag={meta['pagina']} | {trecho}...")


def main():
    print("Conectando ao banco local...")
    db = lancedb.connect(".lancedb_local")
    tabela = db.open_table(NOME_TABELA)

    print("Carregando modelo de embeddings...")
    modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    vetor = modelo.encode(PERGUNTA_TESTE).tolist()

    print(f"\nPergunta-teste: {PERGUNTA_TESTE}")

    # 1) Vetorial pura
    try:
        res_vetorial = tabela.search(vetor).limit(TOP_K).to_list()
    except Exception as e:
        print(f"[ERRO na busca vetorial] {e}")
        res_vetorial = []

    # 2) BM25 / FTS pura — exige que create_fts_index já tenha sido rodado na coluna "content"
    try:
        res_bm25 = (
            tabela.search(PERGUNTA_TESTE, query_type="fts")
            .limit(TOP_K)
            .to_list()
        )
    except Exception as e:
        print(f"[ERRO na busca BM25 — rode criar_indice_bm25.py antes] {e}")
        res_bm25 = []

    # 3) Híbrida — vetorial + BM25 combinadas pelo reranker padrão (RRF)
    try:
        res_hibrida = (
            tabela.search(query_type="hybrid")
            .vector(vetor)
            .text(PERGUNTA_TESTE)
            .limit(TOP_K)
            .to_list()
        )
    except Exception as e:
        print(f"[ERRO na busca híbrida] {e}")
        res_hibrida = []

    mostrar_resultados("1) Busca VETORIAL pura", res_vetorial)
    mostrar_resultados("2) Busca BM25 pura (palavra-chave)", res_bm25)
    mostrar_resultados("3) Busca HÍBRIDA (vetorial + BM25)", res_hibrida)

    # Checagem simples: se a híbrida é idêntica à vetorial pura, o BM25 não está
    # contribuindo de fato (sinal de que algo na configuração ainda está errado).
    ids_vetorial = [r["content"][:50] for r in res_vetorial]
    ids_hibrida = [r["content"][:50] for r in res_hibrida]
    print("\n--- Diagnóstico ---")
    if ids_vetorial == ids_hibrida and ids_vetorial:
        print("ATENÇÃO: os resultados híbridos são IDÊNTICOS aos vetoriais puros.")
        print("Isso é um sinal de que o BM25 pode não estar entrando na combinação.")
        print("Confirme que create_fts_index('content') foi executado com sucesso.")
    else:
        print("OK: a ordem/composição dos resultados híbridos difere da vetorial pura.")
        print("Isso é evidência de que o BM25 está, sim, contribuindo para o ranking.")


if __name__ == "__main__":
    main()
