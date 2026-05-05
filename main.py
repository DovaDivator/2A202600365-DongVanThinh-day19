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

def extract_triples(text):
    """Trích xuất bộ ba kiến thức với logic lọc dữ liệu rác nghiêm ngặt."""
    prompt = f"""
    Nhiệm vụ: Trích xuất các bộ ba kiến thức (Subject, Relationship, Object) từ văn bản dưới đây.
    
    Yêu cầu nghiêm ngặt:
    1. CHUẨN HÓA THỰC THỂ: Sử dụng tên đầy đủ (ví dụ: 'Elon Musk', 'OpenAI').
    2. QUAN HỆ VIẾT HOA: Sử dụng tiếng Anh (ví dụ: FOUNDED_BY, CEO_OF, INVESTED_IN).
    3. CHỈ TRẢ VỀ JSON: Trả về một list các list dạng [["S", "R", "O"], ...].
    4. KHÔNG ĐƯỢC CHỨA: Các số thứ tự đơn lẻ hoặc giá trị 'None' trong bộ ba.
    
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
        
        # Lọc dữ liệu: Loại bỏ các bộ ba chứa 'None', chuỗi rỗng, hoặc chỉ là con số
        valid_triples = []
        for t in raw_triples:
            if isinstance(t, list) and len(t) == 3:
                s, r, o = [str(item).strip() for item in t]
                # Kiểm tra: không phải None, không phải số đơn lẻ, độ dài tên thực thể > 1
                if all(x.lower() != 'none' and not x.isdigit() and len(x) > 1 for x in [s, r, o]):
                    valid_triples.append([s, r, o])
        return valid_triples
    except Exception as e:
        print(f"❌ Lỗi trích xuất: {e}")
        return []

def run_ingestion(titles):
    print("\n--- 📥 Bắt đầu nạp dữ liệu chuẩn hóa từ Wikipedia ---")
    storage.setup_graph_constraints()
    wiki = wikipediaapi.Wikipedia('HybridRAG/1.0', 'vi')
    
    total_triples = 0
    start_time = time.time()
    
    for title in titles:
        print(f"🔍 Đang xử lý: {title}")
        page = wiki.page(title)
        if not page.exists(): continue
        
        content = page.summary + "\n" + page.text[:3000]
        
        # 1. Vector DB
        storage.add_vector_doc(content[:5000], f"wiki_{title}")
        
        # 2. Graph DB (Xử lý theo từng chunk để tăng độ chi tiết)
        chunks = [content[i:i+2000] for i in range(0, len(content), 2000)][:3]
        for chunk in chunks:
            triples = extract_triples(chunk)
            for s, r, o in triples:
                storage.add_graph_triple(s, r, o) # Lưu dữ liệu đã lọc sạch
                total_triples += 1
            
    end_time = time.time()
    print(f"✅ Hoàn thành ({total_triples} bộ ba hợp lệ, {end_time - start_time:.2f}s)")

def run_benchmark():
    """Chạy đánh giá chất lượng câu trả lời."""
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

    flat_rag = FlatRAG(storage)
    graph_rag = GraphRAG(storage)
    hybrid_rag = HybridRAG(storage)

    print(f"\n--- 📊 Đang chạy Benchmark ({len(questions)} câu hỏi) ---")
    results = []
    for i, q in enumerate(questions):
        print(f"Câu {i+1}: {q}")
        ans_flat, _ = flat_rag.query(q)
        ans_graph, _ = graph_rag.query(q)
        ans_hybrid, _ = hybrid_rag.query(q)
        results.append({"q": q, "f": ans_flat, "g": ans_graph, "h": ans_hybrid})

    # Xuất báo cáo Markdown
    with open("benchmark_results.md", "w", encoding="utf-8") as f:
        f.write("# Kết quả So sánh RAG\n\n")
        f.write("| STT | Câu hỏi | Flat RAG | Graph RAG | Hybrid RAG |\n")
        f.write("|-----|---------|----------|-----------|------------|\n")
        for i, res in enumerate(results):
            f.write(f"| {i+1} | {res['q']} | {res['f'][:100]}... | {res['g'][:100]}... | {res['h'][:100]}... |\n")
    print("--- ✅ Benchmark hoàn tất. Đã cập nhật benchmark_results.md ---")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GraphRAG Manager")
    parser.add_argument("--refresh", action="store_true", help="Xóa cũ, nạp mới dữ liệu sạch")
    parser.add_argument("--benchmark", action="store_true", help="Chạy đánh giá câu hỏi")
    args = parser.parse_args()

    topics = ["OpenAI", "Nvidia", "Microsoft", "SpaceX", "Elon Musk"]
    
    try:
        if args.refresh:
            print("--- 🔥 CHẾ ĐỘ REFRESH: Làm sạch và nạp lại dữ liệu ---")
            storage.clear_all_data() # Xóa sạch rác cũ (None, 0-9)
            run_ingestion(topics)
        elif args.benchmark:
            run_benchmark()
        else:
            print("Vui lòng chọn --refresh để nạp dữ liệu hoặc --benchmark để chạy thử.")
    finally:
        storage.close()