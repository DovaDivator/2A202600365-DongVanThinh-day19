import json
import re
import time
import argparse
import wikipediaapi
from openai import OpenAI
from database import StorageManager
from rag_engines import FlatRAG, GraphRAG, HybridRAG

client = OpenAI()
storage = StorageManager()

questions = [
        "Ai là người sáng lập OpenAI?",
        "Microsoft đã đầu tư bao nhiêu tiền vào OpenAI?",
        "Mối quan hệ giữa Sam Altman và OpenAI là gì?",
        "Nvidia sản xuất loại linh kiện nào cho AI?",
        "Elon Musk có vai trò gì trong việc thành lập OpenAI?",
        "Trụ sở chính của OpenAI ở đâu?",
        "Mối quan hệ giữa Microsoft và Nvidia là gì?",
        "SpaceX được sáng lập bởi ai?",
        "Mối quan hệ giữa SpaceX và Elon Musk là gì?",
        "OpenAI được thành lập vào năm nào?",
        "Jensen Huang là ai?",
        "Sản phẩm nổi tiếng nhất của OpenAI là gì?",
        "Nvidia cạnh tranh với ai trong mảng chip?",
        "Microsoft sở hữu bao nhiêu phần trăm OpenAI?",
        "Sam Altman đã từng bị sa thải khỏi vị trí nào?",
        "Tầm nhìn của OpenAI là gì?",
        "Chip H100 là sản phẩm của công ty nào?",
        "Bill Gates sáng lập công ty nào?",
        "Mối liên hệ giữa Tesla và Elon Musk (nếu có trong dữ liệu)?",
        "Tác động của Nvidia đến thị trường AI hiện nay?"
    ]

def extract_triples(text):
    """Trích xuất bộ ba kiến thức và lọc bỏ dữ liệu nhiễu (None, số)."""
    prompt = f"""
    Nhiệm vụ: Trích xuất các bộ ba kiến thức (Subject, Relationship, Object) từ văn bản.
    
    Yêu cầu nghiêm ngặt:
    1. CHUẨN HÓA THỰC THỂ: Sử dụng tên đầy đủ (ví dụ: 'OpenAI', 'Elon Musk'). 
    2. QUAN HỆ VIẾT HOA: Sử dụng tiếng Anh (ví dụ: FOUNDED_BY, HEADQUARTERED_IN).
    3. CHỈ TRẢ VỀ JSON: Trả về list dạng [["S", "R", "O"], ...]. Không giải thích.
    
    Văn bản:
    {text}
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        content = response.choices[0].message.content
        match = re.search(r"(\[[\s\S]*\])", content)
        if not match: return []
        
        raw_triples = json.loads(match.group(1))
        # Lọc bỏ các thực thể là số hoặc 'None' để không làm đứt cầu đồ thị
        valid_triples = []
        for t in raw_triples:
            if isinstance(t, list) and len(t) == 3:
                s, r, o = [str(item).strip() for item in t]
                if all(x.lower() != 'none' and not x.isdigit() and len(x) > 1 for x in [s, r, o]):
                    valid_triples.append([s, r, o])
        return valid_triples
    except Exception as e:
        print(f"❌ Lỗi trích xuất: {e}")
        return []

def main_v2(query_str):
    """Hàm chạy quy trình RAG với debug chi tiết từng đoạn."""
    print(f"\n{'='*20} 🔍 DEBUG MODE: START {'='*20}")
    
    # [ĐOẠN 1] Khởi tạo các engine
    print(f"[STEP 1] Khởi tạo các engine RAG...")
    flat_rag = FlatRAG(storage)
    graph_rag = GraphRAG(storage)
    hybrid_rag = HybridRAG(storage)
    
    print(f"[STEP 2] Đang xử lý truy vấn: '{query_str}'")
    print("-" * 60)

    # [ĐOẠN 2] Chạy và Debug Flat RAG
    print(f"DEBUG: Đang chạy Flat RAG (Vector Search)...")
    start_flat = time.time()
    ans_flat, context_flat = flat_rag.query(query_str)
    print(f"   -> Thời gian: {time.time() - start_flat:.2f}s")
    print(f"   -> Context mẫu: {str(context_flat)[:150]}...")

    # [ĐOẠN 3] Chạy và Debug Graph RAG (Kiểm tra bắc cầu)
    print(f"\nDEBUG: Đang chạy Graph RAG (Knowledge Graph)...")
    start_graph = time.time()
    ans_graph, context_graph = graph_rag.query(query_str)
    
    # Chẩn đoán dữ liệu None hoặc thực thể rác
    none_count = str(context_graph).count("None")
    print(f"   -> Thời gian: {time.time() - start_graph:.2f}s")
    print(f"   -> Số lỗi 'None' phát hiện trong Graph Context: {none_count}")
    
    # [ĐOẠN 4] Chạy và Debug Hybrid RAG
    print(f"\nDEBUG: Đang chạy Hybrid RAG (Kết hợp)...")
    start_hybrid = time.time()
    ans_hybrid, _ = hybrid_rag.query(query_str)
    print(f"   -> Thời gian: {time.time() - start_hybrid:.2f}s")

    # [ĐOẠN 5] Show kết quả ra ngoài
    print(f"\n{'='*20} 🏆 FINAL RESULTS {'='*20}")
    print(f"CÂU HỎI: {query_str}")
    print("-" * 60)
    print(f"🔹 1. FLAT RAG RESULT:\n{ans_flat}\n")
    print(f"🔹 2. GRAPH RAG RESULT:\n{ans_graph}\n")
    print(f"🔹 3. HYBRID RAG RESULT (TỐI ƯU):\n{ans_hybrid}")
    print(f"{'='*60}\n")

def run_ingestion(titles):
    print("--- Bắt đầu nạp dữ liệu chuẩn hóa ---")
    storage.setup_graph_constraints()
    wiki = wikipediaapi.Wikipedia('HybridRAG/1.0', 'vi')
    
    for title in titles:
        print(f"Đang xử lý bài: {title}")
        page = wiki.page(title)
        if not page.exists(): continue
        
        content = page.summary + "\n" + page.text[:3000]
        storage.add_vector_doc(content, f"wiki_{title}")
        
        chunks = [content[i:i+2000] for i in range(0, len(content), 2000)][:3]
        for chunk in chunks:
            triples = extract_triples(chunk)
            for s, r, o in triples:
                storage.add_graph_triple(s, r, o)[cite: 1]
            
    print("--- Hoàn thành nạp dữ liệu sạch ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Nạp lại dữ liệu sạch")
    parser.add_argument("--query", type=str, help="Câu hỏi cần chạy debug")
    args = parser.parse_args()

    topics = ["OpenAI", "Elon Musk", "Microsoft", "Nvidia"]
    
    try:
        if args.refresh:
            storage.clear_all_data() # Xóa sạch rác cũ (None, 0-9)
            run_ingestion(topics)
        elif args.query:
            main_v2(args.query)
        else:
            # Mặc định chạy một câu hỏi đòi hỏi bắc cầu
            main_v2("Trụ sở của OpenAI ở đâu và ai là người sáng lập?")
    finally:
        storage.close()