import lancedb

print("Conectando ao banco local...")
db = lancedb.connect(".lancedb_local")

# CORREÇÃO 1: Abrindo o nome real da tabela que vocês criaram no script de chunks
nome_tabela = "relatorio_abono_hibrido"

nomes_tabelas = db.table_names() if hasattr(db, "table_names") else db.list_tables()

if nome_tabela in nomes_tabelas:
    tabela = db.open_table(nome_tabela)

    print("Criando índice híbrido (BM25) para busca por palavras-chave...")
    # CORREÇÃO 2: Indexando a coluna 'content', onde vocês realmente guardaram o texto
    tabela.create_fts_index("content", replace=True)

    print("[SUCESSO] Índice BM25 criado! O LanceDB agora suporta RAG Híbrido.")
else:
    print(f"Erro: A tabela '{nome_tabela}' não existe no banco local.")
    print("Execute o seu script 'fazer_chunks.py' primeiro para gerar a tabela.")