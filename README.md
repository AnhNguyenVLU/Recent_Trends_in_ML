# Recent Trends in Machine Learning — Kho tài liệu và Bài Lab

Chào mừng đến với kho tài liệu **Recent Trends in Machine Learning** dành cho sinh viên Khoa Công nghệ Thông tin, Đại học Văn Lang.

Kho này tập trung vào các *xu hướng mới nhất* của Machine Learning (2020-2025): Transfer Learning, Vision Transformers, Self-Supervised Learning, Multi-modal (CLIP), Diffusion Models, LLM/RAG, Graph Neural Networks, Explainable AI.

Đây là môn *nâng cao* — sinh viên cần đã hoàn thành:
- Machine Learning cơ bản (KNN, Decision Tree, SVM, ...).
- Deep Learning cơ bản (ANN, CNN, RNN, Transformer).

Mỗi lab gồm: **lý thuyết** giải thích "vì sao" → **thực hành** chạy được → **bài tập về nhà** có hint (không có lời giải).

## Cấu trúc kho

```
Recent_Trends_in_ML/
├── 01. Transfer_Learning/            # Pretrained model, fine-tuning, feature extraction
├── 02. Vision_Transformer/           # ViT — Transformer cho ảnh
├── 03. Self_Supervised_Learning/     # SimCLR, MAE — học không cần nhãn
├── 04. CLIP_Multimodal/              # CLIP — kết nối ảnh + text
├── 05. Diffusion_Models/             # DDPM — vua mới của generative AI
├── 06. LLM_Prompting_RAG/            # LLM + Prompt engineering + Retrieval-Augmented Generation
├── 07. Graph_Neural_Networks/        # GCN, GAT cho dữ liệu graph
├── 08. Explainable_AI/               # LIME, SHAP, Grad-CAM
└── README.md
```

## Tổng quan các xu hướng

| # | Lab | Năm | Bài báo gốc |
|---|---|---|---|
| 01 | Transfer Learning | 2014+ | Yosinski et al. — \"How transferable are features in DNN?\" |
| 02 | Vision Transformer | 2020 | Dosovitskiy et al. — \"An Image is Worth 16×16 Words\" |
| 03 | Self-Supervised | 2020 | SimCLR (Chen), MAE (He) |
| 04 | CLIP | 2021 | Radford et al. — \"Learning Transferable Visual Models from NL\" |
| 05 | Diffusion (DDPM) | 2020 | Ho, Jain, Abbeel — \"Denoising Diffusion Probabilistic Models\" |
| 06 | LLM + RAG | 2020+ | GPT-3 (Brown), RAG (Lewis) |
| 07 | Graph Neural Nets | 2017 | GCN (Kipf), GAT (Veličković) |
| 08 | Explainable AI | 2016+ | LIME (Ribeiro), SHAP (Lundberg) |

## Lộ trình 8 tuần đề xuất

| Tuần | Lab | Tập trung |
|---|---|---|
| 1 | 01. Transfer Learning | Tận dụng pretrained model — bài cơ bản nhất |
| 2 | 02. Vision Transformer | Chuyển từ CNN sang Transformer cho ảnh |
| 3 | 03. Self-Supervised | Học mà không cần nhãn |
| 4 | 04. CLIP & Multi-modal | Kết nối ảnh ↔ text |
| 5 | 05. Diffusion Models | Generative AI hiện đại |
| 6 | 06. LLM + RAG | Pipeline NLP hiện đại |
| 7 | 07. Graph Neural Networks | Mở rộng sang dữ liệu phi grid |
| 8 | 08. Explainable AI | Hiểu và audit model |

## Mục tiêu môn học

Sau khi hoàn thành, sinh viên có thể:
- Hiểu kiến trúc & ý tưởng cốt lõi của các model nổi bật giai đoạn 2020-2025.
- Sử dụng pretrained model một cách hiệu quả (HuggingFace, timm, open_clip).
- Phân biệt được khi nào dùng SSL, khi nào CLIP, khi nào Diffusion.
- Build pipeline RAG cơ bản từ scratch.
- Áp dụng XAI để debug và audit model.
- Đọc và hiểu paper ML hiện đại (mỗi lab có link paper gốc).

## Yêu cầu môi trường

```bash
# Cốt lõi
pip install torch torchvision numpy matplotlib pandas scikit-learn

# Cho từng lab
pip install timm                    # Lab 02 (ViT pretrained)
pip install open_clip_torch         # Lab 04 (CLIP)
pip install transformers            # Lab 06 (LLM)
pip install sentence-transformers   # Lab 06 (RAG)
pip install torch-geometric         # Lab 07 (GNN, optional cho bài tập)
pip install lime shap               # Lab 08 (XAI)
pip install networkx                # Lab 07 (graph viz)
```

**Khuyến nghị mạnh: dùng Google Colab nếu không có GPU.** Một số lab (ViT, Diffusion) train chậm trên CPU.

## Quy tắc nộp bài tập

1. Mỗi bài tập có **hint** — không có lời giải. Sinh viên tự code, tự kiểm.
2. Đặt seed (`torch.manual_seed(42)`) để reproducibility.
3. Nộp file `.ipynb` đã chạy với output, đặt tên `[HoTen]_LabX_Homework.ipynb`.
4. Mỗi bài kèm markdown cell ngắn giải thích kết quả/quan sát.

## Bẫy phổ biến với xu hướng mới

| Bẫy | Cách tránh |
|---|---|
| Quên dùng ImageNet mean/std với pretrained model | Luôn `Normalize([0.485,...], [0.229,...])` |
| Train ViT từ đầu trên dataset nhỏ | Dùng pretrained model (timm) |
| SSL không augmentation đủ mạnh → contrastive learning thất bại | Phải có ColorJitter, RandomResizedCrop, blur |
| Dùng CLIP zero-shot mà không thử nhiều prompts | Ensemble nhiều templates |
| Diffusion sample 1 bước → ra noise | Phải lặp đủ T bước (DDPM) hoặc dùng DDIM |
| LLM hallucinate vì không có context | Dùng RAG để grounding |
| GNN quá nhiều layer → over-smoothing | Stick với 2-3 layer cho hầu hết bài |
| XAI explanation tin tuyệt đối | Cross-check nhiều phương pháp |

Chúc các em học tốt và bắt kịp xu hướng AI hiện đại.
