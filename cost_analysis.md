# Phan tich chi phi va hieu nang

Duoi day la ket luan khach quan dua tren benchmark hien tai:

- Graph RAG lam tot o cac cau hoi don entity hoac quan he truc tiep, vi no lay dung du lieu cot loi ma khong can nhieu van canh.
- Graph RAG yeu ro o cac cau hoi multi-hop hoac cac thong tin nam o nhieu "o dao" kien thuc, nen de roi vao trang thai "khong biet".
- Hybrid RAG dang la phuong an can bang nhat hien tai: vector search lap day cac khoang trong ma graph chua phu.

So lieu chi phi hien tai:

- Tong token su dung (Flat RAG): 29133
- Tong token su dung (Graph RAG): 12636
- Thoi gian trung binh moi cau (Flat RAG): 2.17s
- Thoi gian trung binh moi cau (Graph RAG): 1.45s

Ket luan:

- Graph RAG tiet kiem token va nhanh hon Flat RAG, nhung do phu con han che nen do chinh xac khong on dinh khi cau hoi can xau chuoi.
- Hybrid RAG cho thay kien truc ket hop la huong di hop ly nhat cho giai doan hien tai.
- De cai thien do lien ket cua do thi, uu tien 4 huong sau:
  - Chuan hoa va entity linking de gop cac ten thuc the trung lap.
  - Them cac node nguyen ly hoac global context node lam cau noi giua cac cum.
  - Giam resolution trong Louvain de gop cum nho thanh cum lon hon, dac hon.
  - Mo rong prompt tom tat cong dong de yeu cau neu ra cac diem cham giua nhieu linh vuc.
