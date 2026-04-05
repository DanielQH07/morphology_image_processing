from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

# =========================
# Kiểu dữ liệu dùng chung
# =========================
# GrayMatrix: ma trận ảnh xám 2D, mỗi phần tử nằm trong [0, 255]
GrayMatrix = List[List[int]]


def clip_u8(value: int) -> int:
    """
    Ép giá trị về miền ảnh xám 8-bit [0, 255].

    Dùng khi thực hiện các phép trừ hoặc thao tác cường độ,
    để tránh giá trị âm hoặc vượt 255.
    """
    if value < 0:
        return 0
    if value > 255:
        return 255
    return value


def validate_image_and_kernel(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> None:
    """
    Kiểm tra dữ liệu đầu vào:
    1. Ảnh và kernel không được rỗng.
    2. Các hàng phải có cùng số cột.
    3. Anchor phải nằm bên trong kernel.

    Ghi chú:
    - anchor là điểm neo của kernel.
    - Với kernel 3x3 thường dùng anchor = (1, 1), tức là tâm kernel.
    """
    if not image or not image[0]:
        raise ValueError("Image must be a non-empty 2D matrix.")
    if not kernel or not kernel[0]:
        raise ValueError("Kernel must be a non-empty 2D matrix.")

    w = len(image[0])
    kw = len(kernel[0])

    for row in image:
        if len(row) != w:
            raise ValueError("Image rows must have the same length.")

    for row in kernel:
        if len(row) != kw:
            raise ValueError("Kernel rows must have the same length.")

    ar, ac = anchor
    if ar < 0 or ac < 0 or ar >= len(kernel) or ac >= len(kernel[0]):
        raise ValueError("Anchor must be inside kernel.")


def to_gray_matrix(img: Sequence[Sequence[int]]) -> GrayMatrix:
    """
    Chuẩn hóa dữ liệu đầu vào thành ma trận ảnh xám hợp lệ.
    Mọi phần tử sẽ được ép về int và nằm trong [0, 255].
    """
    return [[clip_u8(int(v)) for v in row] for row in img]


def zeros_like(image: GrayMatrix) -> GrayMatrix:
    """
    Tạo ma trận toàn 0 cùng kích thước với ảnh đầu vào.
    Thường dùng để khởi tạo ảnh kết quả.
    """
    return [[0] * len(image[0]) for _ in range(len(image))]


def get_pixel_with_padding(image: GrayMatrix, r: int, c: int, pad_value: int) -> int:
    """
    Lấy pixel tại vị trí (r, c).
    Nếu vượt biên ảnh thì trả về pad_value.

    Điểm quan trọng:
    - grayscale dilation thường pad bằng 0
    - grayscale erosion thường pad bằng 255

    Vì:
    - dilation lấy max -> pad 0 ít ảnh hưởng nhất
    - erosion lấy min -> pad 255 ít ảnh hưởng nhất
    """
    if 0 <= r < len(image) and 0 <= c < len(image[0]):
        return image[r][c]
    return pad_value


def grayscale_dilate(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> GrayMatrix:
    """
    Flat grayscale dilation: lấy giá trị lớn nhất (max)
    trong vùng lân cận tại các vị trí kernel != 0.

    Ý tưởng:
    - Thay vì làm việc trên ảnh nhị phân 0/1,
      ở đây ta làm việc trên cường độ xám.
    - Mỗi pixel đầu ra là giá trị sáng nhất trong lân cận đang xét.

    Tác dụng trực quan:
    - vùng sáng có xu hướng lan rộng
    - các chi tiết sáng nhỏ có thể được nhấn mạnh hơn
    """
    image = to_gray_matrix(image)

    # Chuẩn hóa kernel về dạng flat structuring element:
    # chỉ quan tâm vị trí nào được xét (1) hay bỏ qua (0)
    kernel = [[1 if v != 0 else 0 for v in row] for row in kernel]
    validate_image_and_kernel(image, kernel, anchor)

    h = len(image)
    w = len(image[0])
    kh = len(kernel)
    kw = len(kernel[0])
    ar, ac = anchor

    out = zeros_like(image)

    for i in range(h):
        for j in range(w):
            # Vì dilation lấy max nên khởi tạo từ 0
            mx = 0

            for u in range(kh):
                for v in range(kw):
                    if kernel[u][v] == 0:
                        continue

                    # Ánh xạ ngược từ pixel đầu ra về vùng lân cận ảnh gốc
                    rr = i - (u - ar)
                    cc = j - (v - ac)

                    # Với dilation, padding = 0 để không làm tăng max giả tạo
                    val = get_pixel_with_padding(image, rr, cc, 0)
                    if val > mx:
                        mx = val

            out[i][j] = mx

    return out


def grayscale_erode(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> GrayMatrix:
    """
    Flat grayscale erosion: lấy giá trị nhỏ nhất (min)
    trong vùng lân cận tại các vị trí kernel != 0.

    Ý tưởng:
    - Mỗi pixel đầu ra là giá trị tối nhất trong vùng lân cận đang xét.

    Tác dụng trực quan:
    - vùng tối có xu hướng lan rộng
    - các chi tiết sáng nhỏ dễ bị loại bớt
    """
    image = to_gray_matrix(image)
    kernel = [[1 if v != 0 else 0 for v in row] for row in kernel]
    validate_image_and_kernel(image, kernel, anchor)

    h = len(image)
    w = len(image[0])
    kh = len(kernel)
    kw = len(kernel[0])
    ar, ac = anchor

    out = zeros_like(image)

    for i in range(h):
        for j in range(w):
            # Vì erosion lấy min nên khởi tạo từ giá trị lớn nhất 255
            mn = 255

            for u in range(kh):
                for v in range(kw):
                    if kernel[u][v] == 0:
                        continue

                    rr = i + (u - ar)
                    cc = j + (v - ac)

                    # Với erosion, padding = 255 để không làm giảm min giả tạo
                    val = get_pixel_with_padding(image, rr, cc, 255)
                    if val < mn:
                        mn = val

            out[i][j] = mn

    return out


def grayscale_opening(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> GrayMatrix:
    """
    Opening = erosion rồi dilation.

    Ý nghĩa với ảnh xám:
    - loại bỏ các chi tiết sáng nhỏ
    - làm mượt đỉnh sáng nhỏ, nhiễu sáng nhỏ
    """
    return grayscale_dilate(grayscale_erode(image, kernel, anchor), kernel, anchor)


def grayscale_closing(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> GrayMatrix:
    """
    Closing = dilation rồi erosion.

    Ý nghĩa với ảnh xám:
    - lấp các chi tiết tối nhỏ
    - làm mượt các rãnh tối nhỏ
    """
    return grayscale_erode(grayscale_dilate(image, kernel, anchor), kernel, anchor)


def grayscale_reconstruction_by_dilation(
    marker: GrayMatrix,
    mask: GrayMatrix,
    kernel: GrayMatrix,
    anchor: Tuple[int, int],
    max_iter: int = 1000,
) -> GrayMatrix:
    """
    Geodesic reconstruction by dilation dưới ràng buộc mask.

    Ý tưởng:
    - bắt đầu từ marker
    - lặp: dilation(marker hiện tại) rồi chặn bởi mask bằng phép min
    - dừng khi không đổi nữa

    Ý nghĩa:
    - marker là "hạt giống" ban đầu
    - mask là giới hạn trên, không cho marker phát triển vượt quá ảnh mask
    - reconstruction giúp khôi phục cấu trúc liên thông theo hướng có kiểm soát
    """
    marker = to_gray_matrix(marker)
    mask = to_gray_matrix(mask)
    validate_image_and_kernel(marker, kernel, anchor)

    h = len(marker)
    w = len(marker[0])
    if len(mask) != h or len(mask[0]) != w:
        raise ValueError("Marker and mask must have same size.")

    # Đảm bảo marker ban đầu không vượt quá mask
    current = [[min(marker[i][j], mask[i][j]) for j in range(w)] for i in range(h)]

    for _ in range(max_iter):
        d = grayscale_dilate(current, kernel, anchor)

        # Chặn kết quả dilation bởi mask
        nxt = [[min(d[i][j], mask[i][j]) for j in range(w)] for i in range(h)]

        # Hội tụ: không thay đổi thêm
        if nxt == current:
            return nxt

        current = nxt

    return current


def grayscale_gradient(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> GrayMatrix:
    """
    Morphological gradient = dilation - erosion.

    Ý nghĩa:
    - nhấn mạnh vùng biên, nơi có thay đổi cường độ
    - thường dùng để phát hiện rìa hoặc làm nổi contour
    """
    d = grayscale_dilate(image, kernel, anchor)
    e = grayscale_erode(image, kernel, anchor)

    h = len(image)
    w = len(image[0])
    out = zeros_like(image)

    for i in range(h):
        for j in range(w):
            out[i][j] = clip_u8(d[i][j] - e[i][j])

    return out


def grayscale_tophat(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> GrayMatrix:
    """
    Top-hat = image - opening(image)

    Ý nghĩa:
    - giữ lại các chi tiết sáng nhỏ hơn kích thước kernel
    - rất hữu ích để phát hiện đốm sáng, chi tiết sáng nhỏ, highlight nhỏ
    """
    o = grayscale_opening(image, kernel, anchor)

    h = len(image)
    w = len(image[0])
    out = zeros_like(image)

    for i in range(h):
        for j in range(w):
            out[i][j] = clip_u8(image[i][j] - o[i][j])

    return out


def grayscale_blackhat(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> GrayMatrix:
    """
    Black-hat = closing(image) - image

    Ý nghĩa:
    - giữ lại các chi tiết tối nhỏ hơn kích thước kernel
    - hữu ích để phát hiện lỗ tối, rãnh tối, chi tiết tối nhỏ
    """
    c = grayscale_closing(image, kernel, anchor)

    h = len(image)
    w = len(image[0])
    out = zeros_like(image)

    for i in range(h):
        for j in range(w):
            out[i][j] = clip_u8(c[i][j] - image[i][j])

    return out


def granulometry(image: GrayMatrix, max_size: int = 7, step: int = 2) -> Dict[int, int]:
    """
    Tính granulometry bằng cách đo tổng cường độ sau các phép opening
    với kernel có kích thước tăng dần.

    Ý tưởng:
    - opening với kernel nhỏ sẽ giữ lại nhiều cấu trúc hơn
    - opening với kernel lớn sẽ loại bỏ dần các chi tiết nhỏ
    - theo dõi tổng cường độ còn lại giúp ta ước lượng phân bố kích thước cấu trúc

    Kết quả:
    - dict dạng {kernel_size: intensity_sum}
    """
    image = to_gray_matrix(image)
    curve: Dict[int, int] = {}

    for size in range(1, max_size + 1, step):
        k = [[1] * size for _ in range(size)]
        a = (size // 2, size // 2)

        opened = grayscale_opening(image, k, a)

        # Dùng int64 để tránh tràn số khi cộng tổng nhiều pixel
        curve[size] = int(np.sum(np.array(opened, dtype=np.int64)))

    return curve


def load_gray_image(path: str) -> GrayMatrix:
    """
    Đọc ảnh từ file và chuyển sang grayscale.
    """
    img_origin = cv2.imread(path)
    if img_origin is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    img = cv2.cvtColor(img_origin, cv2.COLOR_BGR2GRAY)
    return to_gray_matrix(img.tolist())


def to_uint8_image(image: GrayMatrix) -> np.ndarray:
    """
    Chuyển GrayMatrix sang numpy uint8 để dùng với OpenCV.
    """
    return np.array(to_gray_matrix(image), dtype=np.uint8)


def compare_with_opencv(image: GrayMatrix, kernel: GrayMatrix, anchor: Tuple[int, int]) -> None:
    """
    So sánh các phép morphology grayscale tự cài đặt với OpenCV.

    In ra True/False để kiểm tra kết quả có khớp hoàn toàn không.

    Lưu ý:
    - OpenCV dùng anchor theo (x, y) = (col, row)
    - code này dùng (row, col)
    -> cần đảo thứ tự khi truyền vào OpenCV
    """
    src = to_uint8_image(image)
    k = np.array([[1 if v != 0 else 0 for v in row] for row in kernel], dtype=np.uint8)

    custom_d = to_uint8_image(grayscale_dilate(image, kernel, anchor))
    custom_e = to_uint8_image(grayscale_erode(image, kernel, anchor))
    custom_o = to_uint8_image(grayscale_opening(image, kernel, anchor))
    custom_c = to_uint8_image(grayscale_closing(image, kernel, anchor))
    custom_g = to_uint8_image(grayscale_gradient(image, kernel, anchor))
    custom_t = to_uint8_image(grayscale_tophat(image, kernel, anchor))
    custom_b = to_uint8_image(grayscale_blackhat(image, kernel, anchor))

    cv_d = cv2.dilate(src, k, anchor=(anchor[1], anchor[0]), iterations=1)
    cv_e = cv2.erode(src, k, anchor=(anchor[1], anchor[0]), iterations=1)
    cv_o = cv2.morphologyEx(src, cv2.MORPH_OPEN, k, anchor=(anchor[1], anchor[0]))
    cv_c = cv2.morphologyEx(src, cv2.MORPH_CLOSE, k, anchor=(anchor[1], anchor[0]))
    cv_g = cv2.morphologyEx(src, cv2.MORPH_GRADIENT, k, anchor=(anchor[1], anchor[0]))
    cv_t = cv2.morphologyEx(src, cv2.MORPH_TOPHAT, k, anchor=(anchor[1], anchor[0]))
    cv_b = cv2.morphologyEx(src, cv2.MORPH_BLACKHAT, k, anchor=(anchor[1], anchor[0]))

    print("[Compare] Dilation:", np.array_equal(custom_d, cv_d))
    print("[Compare] Erosion:", np.array_equal(custom_e, cv_e))
    print("[Compare] Opening:", np.array_equal(custom_o, cv_o))
    print("[Compare] Closing:", np.array_equal(custom_c, cv_c))
    print("[Compare] Gradient:", np.array_equal(custom_g, cv_g))
    print("[Compare] Top-hat:", np.array_equal(custom_t, cv_t))
    print("[Compare] Black-hat:", np.array_equal(custom_b, cv_b))


def print_matrix(name: str, mat: GrayMatrix) -> None:
    """
    In ma trận ảnh xám ra console cho dễ theo dõi.
    """
    print(f"\n{name}:")
    for row in mat:
        print(" ".join(f"{v:3d}" for v in row))


def sample_data() -> Tuple[GrayMatrix, GrayMatrix, Tuple[int, int]]:
    """
    Tạo dữ liệu mẫu:
    - image: ma trận ảnh xám nhỏ để demo
    - kernel3: kernel 3x3 toàn 1
    - anchor3: tâm kernel
    """
    image = [
        [10, 10, 10, 20, 20, 20, 10],
        [10, 30, 30, 40, 30, 30, 10],
        [10, 30, 80, 90, 80, 30, 10],
        [20, 40, 90, 120, 90, 40, 20],
        [10, 30, 80, 90, 80, 30, 10],
        [10, 30, 30, 40, 30, 30, 10],
        [10, 10, 10, 20, 20, 20, 10],
    ]

    kernel3 = [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    anchor3 = (1, 1)

    return image, kernel3, anchor3


def show_menu() -> None:
    """
    Hiển thị menu chức năng cho grayscale morphology.
    """
    print("\n===== GRAY MORPHO MENU =====")
    print("1. Dilation")
    print("2. Erosion")
    print("3. Opening")
    print("4. Closing")
    print("5. Reconstruction by Dilation")
    print("6. Morphological Gradient")
    print("7. Top-hat")
    print("8. Black-hat")
    print("9. Granulometry")
    print("10. Compare with OpenCV")
    print("0. Exit")


def choose_input_image() -> GrayMatrix:
    """
    Cho người dùng chọn nguồn ảnh đầu vào:
    1. Dùng ma trận mẫu
    2. Đọc ảnh grayscale từ file
    """
    print("\nInput source for gray morphology:")
    print("1. Use sample matrix")
    print("2. Load grayscale image from file")
    choice = input("Choose input source (1/2): ").strip()

    if choice == "2":
        path = input("Enter image path: ").strip()
        return load_gray_image(path)

    return sample_data()[0]


def main() -> None:
    """
    Hàm chạy chính:
    - lấy kernel và anchor mặc định từ sample_data
    - cho người dùng chọn ảnh đầu vào
    - hiển thị menu để test từng phép toán

    Đây là chương trình CLI đơn giản, phù hợp để học morphology mức xám.
    """
    _, kernel, anchor = sample_data()
    image = choose_input_image()

    print_matrix("Input gray image", image)
    print_matrix("Kernel", kernel)
    print(f"Anchor: {anchor}")

    while True:
        show_menu()
        choice = input("Choose an option: ").strip()

        if choice == "0":
            print("Exit.")
            break

        elif choice == "1":
            print_matrix("Dilation", grayscale_dilate(image, kernel, anchor))

        elif choice == "2":
            print_matrix("Erosion", grayscale_erode(image, kernel, anchor))

        elif choice == "3":
            print_matrix("Opening", grayscale_opening(image, kernel, anchor))

        elif choice == "4":
            print_matrix("Closing", grayscale_closing(image, kernel, anchor))

        elif choice == "5":
            # Marker được tạo bằng cách giảm cường độ ảnh gốc đi 20 đơn vị.
            # Mục đích: tạo "hạt giống" thấp hơn mask để reconstruction lan dần lên.
            marker = [[max(v - 20, 0) for v in row] for row in image]
            recon = grayscale_reconstruction_by_dilation(marker, image, kernel, anchor)
            print_matrix("Marker", marker)
            print_matrix("Reconstruction", recon)

        elif choice == "6":
            print_matrix("Gradient", grayscale_gradient(image, kernel, anchor))

        elif choice == "7":
            print_matrix("Top-hat", grayscale_tophat(image, kernel, anchor))

        elif choice == "8":
            print_matrix("Black-hat", grayscale_blackhat(image, kernel, anchor))

        elif choice == "9":
            curve = granulometry(image, max_size=7, step=2)
            print("Granulometry curve (kernel_size -> intensity_sum):")
            for size, total in curve.items():
                print(f"  {size} -> {total}")

        elif choice == "10":
            compare_with_opencv(image, kernel, anchor)

        else:
            print("Invalid option, please choose again.")


if __name__ == "__main__":
    main()