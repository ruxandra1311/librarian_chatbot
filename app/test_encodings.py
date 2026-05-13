from pinecone import Pinecone

pc = Pinecone(api_key="pcsk_3eCj9r_PGGzaA9DDig3fe4tL8iUwq5x7x2LXWCKm3sFjfopSLqwFspcXvYu71ShGwcjsvf", environment="us-east-1")
index = pc.Index("librarian-book-summaries")
stats = index.describe_index_stats()
#print(stats)  # Shows vector count, dimensions, etc.

result = index.fetch(ids=["book_summaries.docx-17-0"])
print(result)