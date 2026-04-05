from collections import deque
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

# =========================
# Kiểu dữ liệu dùng chung
# =========================
# Matrix: ma trận nhị phân 2D, mỗi phần tử là 0 hoặc 1
# Point: tọa độ điểm (row, col)
Matrix = List[List[int]]
Point = Tuple[int, int]


def to_binary_matrix(mat: Sequence[Sequence[int]]) -> Matrix:
    """
    Chuẩn hóa mọi giá trị khác 0 thành 1, giữ nguyên 0.
    Dùng để đảm bảo toàn bộ pipeline chỉ làm việc với ảnh nhị phân.
    """
    return [[1 if v != 0 else 0 for v in row] for row in mat]


def validate_image_and_kernel(image: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> None:
    """
    Kiểm tra dữ liệu đầu vào có hợp lệ hay không:
    1. Image và kernel không được rỗng.
    2. Mỗi hàng phải có cùng số cột -> ma trận phải "vuông vắn".
    3. Anchor phải nằm bên trong kernel.

    Ghi chú:
    - anchor là điểm neo của kernel, tức là điểm đang được đặt trùng vào pixel hiện tại.
    - Ví dụ kernel 3x3 thường dùng anchor = (1,1), tức là tâm kernel.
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


def zeros_like(image: Matrix) -> Matrix:
    """
    Tạo một ma trận toàn 0 có cùng kích thước với image.
    Thường dùng để khởi tạo ảnh đầu ra.
    """
    return [[0] * len(image[0]) for _ in range(len(image))]


def get_pixel_with_zero_padding(image: Matrix, r: int, c: int) -> int:
    """
    Lấy giá trị pixel tại (r, c).
    Nếu vượt ra ngoài biên ảnh thì trả về 0.

    Đây chính là chiến lược zero-padding:
    - phần ngoài ảnh được xem như nền đen
    - giúp các phép hình thái học ở biên xử lý thống nhất
    """
    if 0 <= r < len(image) and 0 <= c < len(image[0]):
        return image[r][c]
    return 0


def add_matrices_or(a: Matrix, b: Matrix) -> Matrix:
    """
    Phép OR logic giữa hai ảnh nhị phân cùng kích thước.
    Dùng nhiều trong skeleton, thickening,...
    """
    h = len(a)
    w = len(a[0])
    out = [[0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            out[i][j] = 1 if (a[i][j] == 1 or b[i][j] == 1) else 0
    return out


def subtract_binary(a: Matrix, b: Matrix) -> Matrix:
    """
    Phép trừ nhị phân A - B:
    kết quả = 1 chỉ khi A = 1 và B = 0.

    Đây không phải phép trừ số học thông thường,
    mà là phép lấy phần còn lại của đối tượng.
    """
    h = len(a)
    w = len(a[0])
    out = [[0] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            out[i][j] = 1 if (a[i][j] == 1 and b[i][j] == 0) else 0
    return out


def complement(image: Matrix) -> Matrix:
    """
    Lấy ảnh bù:
    0 -> 1
    1 -> 0
    """
    return [[1 - v for v in row] for row in image]


def dilate(image: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> Matrix:
    """
    Phép giãn (Dilation).

    Ý tưởng:
    - Với mỗi pixel đầu ra (i, j), nếu tồn tại ít nhất một vị trí kernel=1
      "chạm" vào pixel foreground của ảnh gốc, thì đầu ra tại (i, j) = 1.
    - Hiểu trực quan: đối tượng sẽ được nở ra.

    Cách cài đặt ở đây là dạng quét từng pixel đầu ra, rồi dò ngược về ảnh gốc
    theo vị trí anchor của kernel.
    """
    image = to_binary_matrix(image)
    kernel = to_binary_matrix(kernel)
    validate_image_and_kernel(image, kernel, anchor)

    h = len(image)
    w = len(image[0])
    kh = len(kernel)
    kw = len(kernel[0])
    ar, ac = anchor

    out = [[0] * w for _ in range(h)]

    for i in range(h):
        for j in range(w):
            hit = False
            for u in range(kh):
                for v in range(kw):
                    # Chỉ xét các phần tử 1 của kernel
                    if kernel[u][v] == 0:
                        continue

                    # Ánh xạ vị trí kernel về ảnh gốc
                    rr = i - (u - ar)
                    cc = j - (v - ac)

                    # Chỉ cần một điểm trùng foreground là đủ để pixel đầu ra = 1
                    if get_pixel_with_zero_padding(image, rr, cc) == 1:
                        hit = True
                        break
                if hit:
                    break
            out[i][j] = 1 if hit else 0

    return out


def erode(image: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> Matrix:
    """
    Phép co (Erosion).

    Ý tưởng:
    - Với mỗi pixel đầu ra (i, j), tất cả vị trí kernel=1 phải phủ lên
      foreground của ảnh gốc thì đầu ra mới là 1.
    - Hiểu trực quan: đối tượng sẽ bị co lại.

    Khác với dilation:
    - dilation cần "ít nhất một điểm hợp lệ"
    - erosion cần "mọi điểm bắt buộc đều hợp lệ"
    """
    image = to_binary_matrix(image)
    kernel = to_binary_matrix(kernel)
    validate_image_and_kernel(image, kernel, anchor)

    h = len(image)
    w = len(image[0])
    kh = len(kernel)
    kw = len(kernel[0])
    ar, ac = anchor

    out = [[0] * w for _ in range(h)]

    for i in range(h):
        for j in range(w):
            ok = True
            for u in range(kh):
                for v in range(kw):
                    if kernel[u][v] == 0:
                        continue

                    # Với erosion, ta kiểm tra mọi điểm kernel có "nằm gọn"
                    # trong đối tượng hay không
                    rr = i + (u - ar)
                    cc = j + (v - ac)

                    if get_pixel_with_zero_padding(image, rr, cc) != 1:
                        ok = False
                        break
                if not ok:
                    break
            out[i][j] = 1 if ok else 0

    return out


def opening(image: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> Matrix:
    """
    Opening = erosion rồi dilation.

    Tác dụng chính:
    - loại bỏ nhiễu nhỏ
    - tách các nối hẹp nhỏ
    - làm mượt biên theo hướng "xóa phần mảnh nhỏ trước rồi nở lại"
    """
    return dilate(erode(image, kernel, anchor), kernel, anchor)


def closing(image: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> Matrix:
    """
    Closing = dilation rồi erosion.

    Tác dụng chính:
    - lấp các lỗ nhỏ
    - nối các khe hẹp
    - làm mượt biên theo hướng "nở ra trước rồi co lại"
    """
    return erode(dilate(image, kernel, anchor), kernel, anchor)


def boundary_extraction(image: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> Matrix:
    """
    Trích xuất biên theo công thức:
    Boundary(A) = A - erosion(A)

    Ý tưởng:
    - phần còn lại sau khi co chính là lớp biên ngoài của vật thể
    """
    image = to_binary_matrix(image)
    return subtract_binary(image, erode(image, kernel, anchor))


def hit_or_miss(
    image: Matrix,
    kernel_hit: Matrix,
    kernel_miss: Matrix,
    anchor_hit: Tuple[int, int],
    anchor_miss: Tuple[int, int],
) -> Matrix:
    """
    Phép Hit-or-Miss:
    - Dùng để tìm mẫu hình cụ thể trong ảnh nhị phân.
    - kernel_hit kiểm tra phần foreground cần khớp.
    - kernel_miss kiểm tra phần background cần khớp.

    Ý tưởng:
    1. Erode ảnh gốc bằng kernel_hit.
    2. Erode ảnh bù bằng kernel_miss.
    3. Chỉ nơi nào cả hai cùng đúng thì mới xem là khớp mẫu.
    """
    image = to_binary_matrix(image)
    comp = complement(image)

    hit = erode(image, kernel_hit, anchor_hit)
    miss = erode(comp, kernel_miss, anchor_miss)

    h = len(image)
    w = len(image[0])
    out = [[0] * w for _ in range(h)]

    for i in range(h):
        for j in range(w):
            out[i][j] = 1 if (hit[i][j] == 1 and miss[i][j] == 1) else 0

    return out


def hole_filling(image: Matrix) -> Matrix:
    """
    Lấp lỗ trong đối tượng bằng flood-fill từ nền biên.

    Ý tưởng:
    - Lấy ảnh bù inv = complement(image)
      -> khi đó lỗ bên trong và nền ngoài đều thành 1.
    - Duyệt BFS/queue từ các pixel biên của inv để đánh dấu vùng nền ngoài.
    - Những pixel inv=1 nhưng KHÔNG được chạm tới từ biên chính là lỗ.
    - Gán các pixel đó thành 1 trong ảnh kết quả.

    Đây là cách rất trực quan và dễ hiểu để fill hole.
    """
    image = to_binary_matrix(image)
    h = len(image)
    w = len(image[0])

    inv = complement(image)
    visited = [[0] * w for _ in range(h)]
    q: deque[Point] = deque()

    # Khởi tạo BFS từ viền trái/phải
    for i in range(h):
        for j in [0, w - 1]:
            if inv[i][j] == 1 and visited[i][j] == 0:
                visited[i][j] = 1
                q.append((i, j))

    # Khởi tạo BFS từ viền trên/dưới
    for j in range(w):
        for i in [0, h - 1]:
            if inv[i][j] == 1 and visited[i][j] == 0:
                visited[i][j] = 1
                q.append((i, j))

    # 4-connectivity để flood vùng nền ngoài
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while q:
        x, y = q.popleft()
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < h and 0 <= ny < w:
                if inv[nx][ny] == 1 and visited[nx][ny] == 0:
                    visited[nx][ny] = 1
                    q.append((nx, ny))

    # Những pixel inv=1 nhưng không được thăm chính là lỗ
    out = [row[:] for row in image]
    for i in range(h):
        for j in range(w):
            if inv[i][j] == 1 and visited[i][j] == 0:
                out[i][j] = 1

    return out


def connected_components(image: Matrix, connectivity: int = 8) -> List[Matrix]:
    """
    Tách các thành phần liên thông trong ảnh nhị phân.

    connectivity:
    - 4: chỉ nối theo trên/dưới/trái/phải
    - 8: thêm cả các đường chéo

    Kết quả:
    - trả về danh sách các ảnh nhị phân con,
      mỗi ảnh chỉ chứa đúng 1 connected component.
    """
    image = to_binary_matrix(image)
    h = len(image)
    w = len(image[0])

    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    if connectivity == 4:
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        ]

    visited = [[0] * w for _ in range(h)]
    components: List[Matrix] = []

    for i in range(h):
        for j in range(w):
            # Gặp một pixel foreground chưa thăm -> bắt đầu BFS cho 1 component mới
            if image[i][j] == 1 and visited[i][j] == 0:
                comp = [[0] * w for _ in range(h)]
                q: deque[Point] = deque([(i, j)])
                visited[i][j] = 1
                comp[i][j] = 1

                while q:
                    x, y = q.popleft()
                    for dx, dy in directions:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < h and 0 <= ny < w:
                            if image[nx][ny] == 1 and visited[nx][ny] == 0:
                                visited[nx][ny] = 1
                                comp[nx][ny] = 1
                                q.append((nx, ny))

                components.append(comp)

    return components


def reconstruction_by_dilation(
    marker: Matrix,
    mask: Matrix,
    kernel: Matrix,
    anchor: Tuple[int, int],
    max_iter: int = 1000,
) -> Matrix:
    """
    Phục hồi hình thái bằng dilation có ràng buộc mask.

    Ý tưởng:
    - Bắt đầu từ marker
    - Lặp: dilation(marker hiện tại) rồi AND với mask
    - Dừng khi hội tụ

    Ý nghĩa:
    - Chỉ cho phép vùng marker lan rộng bên trong mask
    - Rất hữu ích để khôi phục vùng quan tâm có kiểm soát
    """
    marker = to_binary_matrix(marker)
    mask = to_binary_matrix(mask)
    validate_image_and_kernel(marker, kernel, anchor)

    h = len(marker)
    w = len(marker[0])
    if len(mask) != h or len(mask[0]) != w:
        raise ValueError("Marker and mask must have same size.")

    # Marker ban đầu cũng phải nằm trong mask
    current = [[marker[i][j] & mask[i][j] for j in range(w)] for i in range(h)]

    for _ in range(max_iter):
        d = dilate(current, kernel, anchor)
        nxt = [[d[i][j] & mask[i][j] for j in range(w)] for i in range(h)]

        # Hội tụ: không đổi nữa
        if nxt == current:
            return nxt

        current = nxt

    return current


def thinning(image: Matrix) -> Matrix:
    """
    Làm mảnh ảnh nhị phân theo thuật toán Zhang-Suen.

    Mục tiêu:
    - Giảm bề dày nét nhưng vẫn giữ topology chính
    - Thường dùng trước skeleton analysis, OCR, shape analysis,...

    Thuật toán gồm 2 sub-iteration lặp đi lặp lại:
    - mỗi vòng xóa những pixel biên thỏa điều kiện
    - nhưng tránh làm gãy cấu trúc liên thông

    Đây là thinning cổ điển, không phải morphological thinning kernel-based.
    """
    img = to_binary_matrix(image)
    h = len(img)
    w = len(img[0])

    def neighbors(x: int, y: int) -> List[int]:
        """
        Trả về 8 láng giềng quanh pixel theo thứ tự p2 ... p9:
            p9 p2 p3
            p8 p1 p4
            p7 p6 p5
        """
        p2 = img[x - 1][y]
        p3 = img[x - 1][y + 1]
        p4 = img[x][y + 1]
        p5 = img[x + 1][y + 1]
        p6 = img[x + 1][y]
        p7 = img[x + 1][y - 1]
        p8 = img[x][y - 1]
        p9 = img[x - 1][y - 1]
        return [p2, p3, p4, p5, p6, p7, p8, p9]

    changed = True
    while changed:
        changed = False
        to_remove: List[Point] = []

        # Bước con 1
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                if img[i][j] != 1:
                    continue

                n = neighbors(i, j)
                n_sum = sum(n)

                # Số lần chuyển từ 0 -> 1 khi đi vòng quanh láng giềng
                # dùng để đảm bảo không phá vỡ liên thông
                transitions = sum((n[k] == 0 and n[(k + 1) % 8] == 1) for k in range(8))

                if 2 <= n_sum <= 6 and transitions == 1 and (n[0] * n[2] * n[4] == 0) and (n[2] * n[4] * n[6] == 0):
                    to_remove.append((i, j))

        if to_remove:
            changed = True
            for i, j in to_remove:
                img[i][j] = 0

        to_remove = []

        # Bước con 2
        for i in range(1, h - 1):
            for j in range(1, w - 1):
                if img[i][j] != 1:
                    continue

                n = neighbors(i, j)
                n_sum = sum(n)
                transitions = sum((n[k] == 0 and n[(k + 1) % 8] == 1) for k in range(8))

                if 2 <= n_sum <= 6 and transitions == 1 and (n[0] * n[2] * n[6] == 0) and (n[0] * n[4] * n[6] == 0):
                    to_remove.append((i, j))

        if to_remove:
            changed = True
            for i, j in to_remove:
                img[i][j] = 0

    return img


def skeleton(image: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> Matrix:
    """
    Skeleton hình thái học.

    Công thức:
    S_k = (A eroded k lần) - opening(A eroded k lần)
    Skeleton = hợp của mọi S_k

    Ý tưởng:
    - Lặp erosion dần dần
    - Ở mỗi mức, lấy phần "trung tâm" còn lại sau khi bỏ lớp ngoài
    - Gộp tất cả các phần đó thành skeleton

    Cách này bám sát định nghĩa hình thái học cổ điển.
    """
    current = to_binary_matrix(image)
    skel = zeros_like(current)

    while any(any(v == 1 for v in row) for row in current):
        opened = opening(current, kernel, anchor)
        skel = add_matrices_or(skel, subtract_binary(current, opened))
        current = erode(current, kernel, anchor)

    return skel


def thickening(
    image: Matrix,
    kernel_hit: Matrix,
    kernel_miss: Matrix,
    anchor_hit: Tuple[int, int],
    anchor_miss: Tuple[int, int]
) -> Matrix:
    """
    Thickening:
    - dùng hit-or-miss để xác định vị trí có thể thêm pixel
    - sau đó OR với ảnh gốc để làm dày đối tượng

    Đây là ý tưởng ngược hướng với thinning.
    """
    hom = hit_or_miss(image, kernel_hit, kernel_miss, anchor_hit, anchor_miss)
    return add_matrices_or(to_binary_matrix(image), hom)


def pruning(image: Matrix, iterations: int = 5) -> Matrix:
    """
    Cắt bớt các nhánh ngắn khỏi skeleton/đường mảnh.

    Ý tưởng:
    - endpoint là pixel có đúng 1 láng giềng foreground
    - mỗi vòng lặp xóa toàn bộ endpoint
    - làm vài lần sẽ xóa được các nhánh ngắn, gai nhỏ, râu thừa

    Lưu ý:
    - nếu iterations quá lớn có thể làm mất chi tiết thật
    """
    out = to_binary_matrix(image)
    h = len(out)
    w = len(out[0])

    directions = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    ]

    for _ in range(iterations):
        endpoints: List[Point] = []

        for i in range(1, h - 1):
            for j in range(1, w - 1):
                if out[i][j] != 1:
                    continue

                neigh = 0
                for dx, dy in directions:
                    if out[i + dx][j + dy] == 1:
                        neigh += 1

                if neigh == 1:
                    endpoints.append((i, j))

        if not endpoints:
            break

        for i, j in endpoints:
            out[i][j] = 0

    return out


def _cross(o: Point, a: Point, b: Point) -> int:
    """
    Tích có hướng OA x OB.
    Dùng trong thuật toán convex hull để kiểm tra rẽ trái/rẽ phải.
    """
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull_points(points: Iterable[Point]) -> List[Point]:
    """
    Tính convex hull cho tập điểm bằng thuật toán Monotonic Chain.

    Kết quả:
    - trả về các đỉnh của bao lồi theo thứ tự quanh biên.
    """
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts

    lower: List[Point] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper: List[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def _point_in_polygon(x: float, y: float, poly: Sequence[Point]) -> bool:
    """
    Kiểm tra một điểm có nằm trong polygon hay không bằng ray casting.

    Ở đây dùng để tô kín phần bên trong convex hull.
    """
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]

        intersects = ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        if intersects:
            inside = not inside

    return inside


def convex_hull(image: Matrix, connectivity: int = 8) -> Matrix:
    """
    Tính convex hull cho từng connected component riêng biệt.

    Quy trình:
    1. Tách từng component.
    2. Lấy toàn bộ pixel foreground của component đó làm tập điểm.
    3. Tính convex hull cho tập điểm.
    4. Rasterize polygon hull thành ảnh nhị phân.

    Làm theo từng component giúp tránh gộp nhiều vật thể rời nhau
    thành một bao lồi lớn chung.
    """
    image = to_binary_matrix(image)
    h = len(image)
    w = len(image[0])
    out = [[0] * w for _ in range(h)]

    for comp in connected_components(image, connectivity=connectivity):
        points = [(i, j) for i in range(h) for j in range(w) if comp[i][j] == 1]
        if not points:
            continue

        hull = _convex_hull_points(points)

        # Nếu component quá ít điểm thì giữ nguyên
        if len(hull) <= 2:
            for i, j in points:
                out[i][j] = 1
            continue

        min_r = min(p[0] for p in hull)
        max_r = max(p[0] for p in hull)
        min_c = min(p[1] for p in hull)
        max_c = max(p[1] for p in hull)

        # Duyệt tâm từng pixel để xem có nằm trong polygon hull hay không
        # Cách này đơn giản, dễ hiểu khi tự cài đặt không dùng thư viện ngoài.
        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                if _point_in_polygon(r + 0.5, c + 0.5, hull):
                    out[r][c] = 1

        # Đảm bảo các đỉnh hull cũng được bật
        for r, c in hull:
            out[r][c] = 1

    return out


def load_binary_image(path: str, threshold: int = 128) -> Matrix:
    """
    Đọc ảnh grayscale từ file rồi nhị phân hóa.

    Ghi chú:
    - Đang dùng cv2.THRESH_BINARY | cv2.THRESH_OTSU
    - Khi dùng OTSU thì threshold truyền vào gần như không còn là ngưỡng cố định,
      vì OTSU sẽ tự tìm ngưỡng tối ưu.
    """
    img_gray = cv2.imread(path, 0)
    if img_gray is None:
        raise FileNotFoundError(f"Cannot read image: {path}")

    _, img = cv2.threshold(img_gray, threshold, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return to_binary_matrix((img // 255).astype(np.uint8).tolist())


def to_uint8_image(image: Matrix) -> np.ndarray:
    """
    Chuyển ảnh nhị phân dạng list 0/1 sang numpy uint8 0/255
    để tiện dùng với OpenCV.
    """
    arr = np.array(to_binary_matrix(image), dtype=np.uint8)
    return arr * 255


def compare_with_opencv(binary_img: Matrix, kernel: Matrix, anchor: Tuple[int, int]) -> None:
    """
    So sánh kết quả custom implementation với OpenCV.

    Mục đích:
    - kiểm chứng các phép cơ bản dilation / erosion / opening / closing
    - in ra True/False để xem có khớp hoàn toàn hay không

    Lưu ý:
    - OpenCV dùng anchor theo thứ tự (x, y) = (col, row)
    - còn code này đang lưu anchor dạng (row, col)
    -> vì vậy phải đảo thứ tự khi truyền vào OpenCV
    """
    src = to_uint8_image(binary_img)
    k = np.array(to_binary_matrix(kernel), dtype=np.uint8)

    custom_d = to_uint8_image(dilate(binary_img, kernel, anchor))
    custom_e = to_uint8_image(erode(binary_img, kernel, anchor))
    custom_o = to_uint8_image(opening(binary_img, kernel, anchor))
    custom_c = to_uint8_image(closing(binary_img, kernel, anchor))

    cv_d = cv2.dilate(src, k, anchor=(anchor[1], anchor[0]), iterations=1)
    cv_e = cv2.erode(src, k, anchor=(anchor[1], anchor[0]), iterations=1)
    cv_o = cv2.morphologyEx(src, cv2.MORPH_OPEN, k, anchor=(anchor[1], anchor[0]))
    cv_c = cv2.morphologyEx(src, cv2.MORPH_CLOSE, k, anchor=(anchor[1], anchor[0]))

    print("[Compare] Dilation:", np.array_equal(custom_d, cv_d))
    print("[Compare] Erosion:", np.array_equal(custom_e, cv_e))
    print("[Compare] Opening:", np.array_equal(custom_o, cv_o))
    print("[Compare] Closing:", np.array_equal(custom_c, cv_c))


def print_matrix(name: str, mat: Matrix) -> None:
    """
    In ma trận ra console cho dễ quan sát.
    """
    print(f"\n{name}:")
    for row in mat:
        print(" ".join(str(v) for v in row))


def sample_data() -> Tuple[Matrix, Matrix, Tuple[int, int], Matrix, Matrix]:
    """
    Tạo dữ liệu mẫu để test nhanh toàn bộ chương trình.

    image:
    - một hình nhị phân đơn giản để quan sát các phép toán

    kernel3:
    - kernel vuông 3x3 toàn 1, rất phổ biến trong morphology cơ bản

    kernel_hit / kernel_miss:
    - cặp kernel ví dụ cho hit-or-miss
    """
    image = [
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 1, 0],
    ]

    kernel3 = [
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
    ]
    anchor3 = (1, 1)

    kernel_hit = [
        [0, 1, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    kernel_miss = [
        [0, 0, 0],
        [1, 0, 1],
        [0, 0, 0],
    ]

    return image, kernel3, anchor3, kernel_hit, kernel_miss


def show_menu() -> None:
    """
    In menu chức năng ra màn hình.
    """
    print("\n===== BINARY MORPHO MENU =====")
    print("1. Dilation")
    print("2. Erosion")
    print("3. Opening")
    print("4. Closing")
    print("5. Boundary Extraction")
    print("6. Hit-or-Miss")
    print("7. Hole Filling")
    print("8. Connected Components")
    print("9. Reconstruction by Dilation")
    print("10. Skeleton")
    print("11. Thickening")
    print("12. Thinning (Zhang-Suen)")
    print("13. Convex Hull")
    print("14. Pruning")
    print("15. Compare with OpenCV")
    print("0. Exit")


def main() -> None:
    """
    Hàm chạy chính:
    - nạp dữ liệu mẫu
    - hiển thị menu
    - cho người dùng chọn phép toán để xem kết quả

    Đây là kiểu CLI demo đơn giản, phù hợp để học và test từng phép riêng lẻ.
    """
    image, kernel, anchor, kernel_hit, kernel_miss = sample_data()

    print_matrix("Input image", image)
    print_matrix("Kernel", kernel)
    print(f"Anchor: {anchor}")

    while True:
        show_menu()
        choice = input("Choose an option: ").strip()

        if choice == "0":
            print("Exit.")
            break

        elif choice == "1":
            print_matrix("Dilation", dilate(image, kernel, anchor))

        elif choice == "2":
            print_matrix("Erosion", erode(image, kernel, anchor))

        elif choice == "3":
            print_matrix("Opening", opening(image, kernel, anchor))

        elif choice == "4":
            print_matrix("Closing", closing(image, kernel, anchor))

        elif choice == "5":
            print_matrix("Boundary", boundary_extraction(image, kernel, anchor))

        elif choice == "6":
            print_matrix("Hit-or-Miss", hit_or_miss(image, kernel_hit, kernel_miss, (1, 1), (1, 1)))

        elif choice == "7":
            print_matrix("Hole filling", hole_filling(image))

        elif choice == "8":
            comps = connected_components(image, connectivity=8)
            print(f"Total components: {len(comps)}")
            for idx, comp in enumerate(comps, start=1):
                print_matrix(f"Component {idx}", comp)

        elif choice == "9":
            # marker là điểm mầm ban đầu để lan rộng trong mask = image
            marker = [
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ]
            out = reconstruction_by_dilation(marker, image, kernel, anchor)
            print_matrix("Marker", marker)
            print_matrix("Reconstruction", out)

        elif choice == "10":
            print_matrix("Skeleton", skeleton(image, kernel, anchor))

        elif choice == "11":
            print_matrix("Thickening", thickening(image, kernel_hit, kernel_miss, (1, 1), (1, 1)))

        elif choice == "12":
            print_matrix("Thinning", thinning(image))

        elif choice == "13":
            print_matrix("Convex Hull", convex_hull(image, connectivity=8))

        elif choice == "14":
            # Thường pruning áp dụng sau thinning/skeleton để bỏ gai ngắn
            thin = thinning(image)
            print_matrix("Pruning", pruning(thin, iterations=3))

        elif choice == "15":
            compare_with_opencv(image, kernel, anchor)

        else:
            print("Invalid option, please choose again.")


if __name__ == "__main__":
    main()