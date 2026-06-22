import json
import os
import time
import glob
from sentence_transformers import SentenceTransformer
import lancedb

print("Carregando modelo local de embeddings (só demora na primeira vez)...")
modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

def extrair_texto_recursivo(item):
    """Extrai recursivamente todo texto legível de uma estrutura aninhada,
    ignorando blocos de imagem e metadados (bbox, paths, etc)."""
    textos = []

    if isinstance(item, dict):
        if item.get("type") == "image":
            return ""  # ignora blocos de imagem
        for chave, valor in item.items():
            if chave in ("bbox", "image_source", "path", "page_idx", "level", "type"):
                continue
            textos.append(extrair_texto_recursivo(valor))
    elif isinstance(item, list):
        for elemento in item:
            textos.append(extrair_texto_recursivo(elemento))
    elif isinstance(item, str):
        textos.append(item)

    return " ".join(t for t in textos if t)

def quebrar_texto_em_chunks(texto, tamanho=800, sobreposicao=150):
    chunks = []
    if not texto:
        return chunks
    inicio = 0
    while inicio < len(texto):
        chunks.append(texto[inicio:inicio + tamanho])
        inicio += (tamanho - sobreposicao)
    return chunks

def processar_todos_os_documentos():
    padrao_arquivos = "*_content_list_v2.json"
    arquivos_json = glob.glob(padrao_arquivos)
    if not arquivos_json:
        arquivos_json = glob.glob("../" + padrao_arquivos)
    if not arquivos_json:
        print(f"Erro: Nenhum arquivo correspondente a '{padrao_arquivos}' foi encontrado.")
        return

    print(f"Foram encontrados {len(arquivos_json)} arquivos para processar.")
    chunks_finais = []

    for nome_arquivo in arquivos_json:
        with open(nome_arquivo, "r", encoding="utf-8") as f:
            dados = json.load(f)

        for idx, item in enumerate(dados):
            texto_bloco = extrair_texto_recursivo(item)

            pagina = idx
            if isinstance(item, dict):
                pagina = item.get("page_idx", idx)

            fonte = os.path.basename(nome_arquivo).replace("_content_list_v2.json", "")
            pedacos = quebrar_texto_em_chunks(texto_bloco, tamanho=800, sobreposicao=150)

            for pedaco in pedacos:
                if pedaco.strip():
                    chunks_finais.append({
                        "content": pedaco,
                        "pagina": str(pagina),
                        "fonte": fonte
                    })

    total_chunks = len(chunks_finais)
    print(f"Sucesso! Foram gerados {total_chunks} chunks no total.")

    print("Conectando ao banco de dados LanceDB nativo local...")
    db = lancedb.connect(".lancedb_local")

    print("Gerando embeddings localmente (sem custo, sem limite de cota)...")
    textos = [c["content"] for c in chunks_finais]

    vetores = modelo.encode(textos, show_progress_bar=True, batch_size=32)

    dados_para_salvar = []
    for item, vetor in zip(chunks_finais, vetores):
        dados_para_salvar.append({
            "vector": vetor.tolist(),
            "content": item["content"],
            "meta_data": json.dumps({"pagina": item["pagina"], "fonte": item["fonte"]})
        })

    nomes_tabelas = db.table_names() if hasattr(db, "table_names") else db.list_tables()
    if "relatorio_abono_hibrido" in nomes_tabelas:
        db.drop_table("relatorio_abono_hibrido")
    db.create_table("relatorio_abono_hibrido", data=dados_para_salvar)

    print("\n[SUCESSO] Base de dados unificada gerada localmente na pasta .lancedb_local!")

if __name__ == "__main__":
    processar_todos_os_documentos()