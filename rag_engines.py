import time
import re
from openai import OpenAI
from database import StorageManager
from dotenv import load_dotenv

load_dotenv()

class RAGBase:
    def __init__(self, storage: StorageManager):
        self.client = OpenAI()
        self.storage = storage
        self.total_tokens = 0
        self.total_time = 0

    def track_usage(self, response, start_time):
        self.total_tokens += response.usage.total_tokens
        self.total_time += time.time() - start_time

class FlatRAG(RAGBase):
    def query(self, question):
        start_time = time.time()
        context = self.storage.query_vector(question, n_results=3)
        prompt = f"Dựa vào văn bản sau:\n{context}\n\nHãy trả lời: {question}"
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        self.track_usage(response, start_time)
        return response.choices[0].message.content, context

class GraphRAG(RAGBase):
    def extract_entities(self, question):
        """Trích xuất DANH SÁCH các thực thể từ câu hỏi."""
        prompt = f"Trích xuất tất cả các thực thể quan trọng (tên riêng, tổ chức, sản phẩm) từ câu hỏi: '{question}'. Trả về JSON list các tên thực thể (ví dụ: ['NVIDIA', 'H100'])."
        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        try:
            content = response.choices[0].message.content
            match = re.search(r"(\[[\s\S]*\])", content)
            return eval(match.group(1)) if match else []
        except:
            return []

    def query(self, question):
        start_time = time.time()
        
        # 1. Trích xuất nhiều thực thể
        entities = self.extract_entities(question)
        if not entities:
            # Fallback: dùng chính câu hỏi làm thực thể tìm kiếm linh hoạt
            entities = [question]

        # 2. Truy xuất Local Context (1-hop & 2-hop) cho từng thực thể
        all_local_segments = []
        for entity in entities:
            all_local_segments.append(self.storage.query_graph(entity))
        local_context = "\n".join(list(set(all_local_segments)))
        
        # 3. Truy xuất Global Context (Community Summaries)
        community_summaries = self.storage.query_communities_by_entities(entities)
        global_context = "\n\n".join([f"[Community Summary]: {s}" for s in community_summaries])
        
        # 4. Generation
        combined_context = f"[Chi tiết quan hệ]:\n{local_context}\n\n[Tóm tắt cộng đồng]:\n{global_context}"
        # print(f"Graph RAG - Extracted Entities: {entities}")
        # print(f"Graph RAG - Combined Context: {combined_context[:200]}...")
        
        prompt = f"""
        Dựa vào các kiến thức từ đồ thị kiến thức sau:
        
        {combined_context}
        
        Hãy trả lời câu hỏi: "{question}"
        Yêu cầu:
        - Nếu có thông tin, hãy trả lời chi tiết và đầy đủ.
        - Nếu hoàn toàn không có thông tin trong ngữ cảnh, hãy nói 'Tôi không biết'.
        """
        response = self.client.chat.completions.create(
            model="gpt-4o", # Dùng GPT-4o để tổng hợp kiến thức tốt hơn
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        self.track_usage(response, start_time)
        return response.choices[0].message.content, combined_context

class HybridRAG(RAGBase):
    def query(self, question):
        start_time = time.time()
        # Kết hợp cả Vector và Graph
        vector_context = self.storage.query_vector(question, n_results=2)
        
        graph_engine = GraphRAG(self.storage)
        graph_ans, graph_context = graph_engine.query(question)
        
        combined_context = f"[Vector Context]:\n{vector_context}\n\n[Graph Context]:\n{graph_context}"
        
        prompt = f"Dựa vào các nguồn dữ liệu sau:\n{combined_context}\n\nHãy trả lời: {question}"
        response = self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        self.track_usage(response, start_time)
        return response.choices[0].message.content, combined_context
