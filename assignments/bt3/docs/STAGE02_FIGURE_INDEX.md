# Danh mục hình chọn lọc Stage 02

Tất cả hình chỉ dùng **140 WAV train**; PNG gốc 220 DPI trong `results/bt3/stage02/stage02_delivery_20261207/figures/`. Bốn bản dưới đây được giữ trong BT3 để báo cáo vẫn xem được khi `results/` không được commit.

| Hình | Caption đề xuất | Giải thích | Gốc của run |
|---|---|---|---|
| [Endpoint 04MHB/i](assets/stage02_endpoint_04MHB_i.png) | Biên RMS, vùng full_speech và 1/3 giữa của nguyên âm /i/ ngắn. | Cho thấy lý do giới hạn ngưỡng nhiễu mép. Trục giây quy về WAV gốc. | `figures/endpoint_train_04MHB_i.png` |
| [Tổng quan](assets/stage02_overview.png) | Tỷ lệ phát âm/WAV và số frame của hai vùng trên train. | Minh họa độ dài chuỗi, không phản ánh accuracy. | `figures/overview.png` |
| [Heatmap MFCC](assets/stage02_mfcc_01MDA_a.png) | C0–C12, delta và delta-delta của `train/01MDA/a`. | Cùng chuỗi full_speech; mỗi panel có thang màu riêng. C0 không đồng nghĩa log-energy. | `figures/mfcc_train_01MDA_a.png` |
| [Scatter C1/C2](assets/stage02_scatter_c1_c2.png) | Hai hệ số MFCC tĩnh C1/C2 trên train. | Lấy tối đa 8 frame ngẫu nhiên có seed 42 từ mỗi WAV; hình 2D không dự báo độ chính xác HMM. | `figures/scatter_c1_c2.png` |
