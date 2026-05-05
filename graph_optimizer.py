import networkx as nx
from database import StorageManager
from openai import OpenAI
import json

def run_community_detection():
    db = StorageManager()
    client = OpenAI()
    
    print("1. Đang tải đồ thị từ Neo4j...")
    # Lấy toàn bộ thực thể và quan hệ hiện có
    nodes, edges = db.get_all_entities_and_rels()
    
    if not edges:
        print("❌ Đồ thị chưa có quan hệ để phân cụm. Hãy chạy ingestion trước.")
        return

    # LỌC DỮ LIỆU RÁC TRƯỚC KHI XÂY DỰNG ĐỒ THỊ
    # Chỉ giữ lại các node không phải là 'None' và không phải là số đơn lẻ
    clean_nodes = [n for n in nodes if n and str(n).lower() != 'none' and not str(n).isdigit()]
    
    # Chỉ giữ lại các quan hệ mà cả Subject và Object đều hợp lệ
    clean_edges = []
    for s, o in edges:
        if s in clean_nodes and o in clean_nodes:
            clean_edges.append((s, o))

    print(f"   -> Đã lọc rác: Còn lại {len(clean_nodes)} nút hợp lệ và {len(clean_edges)} quan hệ.")

    # 2. Xây dựng đồ thị NetworkX
    G = nx.Graph()
    G.add_nodes_from(clean_nodes)
    G.add_edges_from(clean_edges)
    
    print(f"2. Đang phân cụm Louvain...")
    # Giam resolution de co xu huong gop cac cum nho thanh cac cum lon hon, dac hon
    communities = nx.community.louvain_communities(G, resolution=0.7)
    
    print(f"3. Đã tìm thấy {len(communities)} cộng đồng. Đang cập nhật Database...")
    for i, comm in enumerate(communities):
        # Gán ID cộng đồng cho từng thực thể trong DB[cite: 2]
        for entity in comm:
            db.assign_community(entity, i)
            
        # 4. Tạo tóm tắt cộng đồng (Chỉ dành cho các cụm có ý nghĩa)
        triples = db.get_community_triples(i)
        
        # Lọc lại triples một lần nữa trước khi gửi cho LLM
        valid_triples = [t for t in triples if all(str(x).lower() != 'none' for x in t)]
        
        if len(valid_triples) < 2: # Cụm quá nhỏ hoặc toàn rác thì bỏ qua
            continue

        print(f"   -> Đang tóm tắt cộng đồng {i} ({len(valid_triples)} quan hệ)...")
        
        # Format dữ liệu để LLM đọc[cite: 2]
        triples_str = "\n".join([f"({s}) -[{r}]-> ({o})" for s, r, o in valid_triples[:40]])
        
        prompt = f"""
        Nhiệm vụ: Viết tóm tắt ngắn cho cộng đồng kiến thức sau.

        Dữ liệu:
        {triples_str}

        Yêu cầu:
        - Nêu chủ đề chính và các thực thể trung tâm của cộng đồng.
        - Chỉ ra các quan hệ quan trọng nhất.
        - Nhấn mạnh các thực thể hoặc sự kiện có thể là "điểm chạm" với lĩnh vực khác, ví dụ: tài chính, nhân sự, đầu tư, đối thủ, sản phẩm, hạ tầng.
        - Nếu cộng đồng có dấu hiệu là một "ốc đảo" kiến thức, hãy nêu 1-2 liên kết cầu nối hợp lý nhất.
        - Không bịa thêm thông tin ngoài dữ liệu đã cho.
        - Viết dưới 150 từ.
        """
        
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            summary = response.choices[0].message.content
            db.save_community_summary(i, summary) # Lưu bản tóm tắt sạch vào DB[cite: 2]
        except Exception as e:
            print(f"      ⚠️ Lỗi khi tóm tắt cụm {i}: {e}")

    db.close()
    print("\n--- ✅ Hoàn thành tối ưu hóa đồ thị và tóm tắt cộng đồng ---")

if __name__ == "__main__":
    run_community_detection()
