# Morphological Image Processing (AIDP)

Project nay gom cac bai thuc hanh toan tu hinh thai hoc cho:
- Anh nhi phan (binary)
- Anh do xam (grayscale)

## Cau truc thu muc

- `binary_morph.py`: Cac ham toan tu hinh thai hoc cho anh nhi phan.
- `gray_morph.py`: Cac ham toan tu hinh thai hoc cho anh do xam.
- `binary_example.ipynb`: Notebook vi du cho binary morphology.
- `gray_example.ipynb`: Notebook vi du cho grayscale morphology.
- `data/binary_matrix/`: Du lieu ma tran nhi phan.
- `data/gray_image/`: Du lieu anh do xam.

## Yeu cau moi truong

- Python 3.10+
- Cac package trong `requirements.txt`

## Cai dat

```bash
pip install -r requirements.txt
```

## Cach chay notebook

```bash
jupyter notebook
```

Sau do mo cac file notebook:
- `binary_example.ipynb`
- `gray_example.ipynb`

## Luu y su dung

- Trong cac cell xu ly anh, thay doi bien `img_path` de tro den anh cua ban.
- Ví dụ

```python
img_path = r"..\\data\\gray_image\\image.png"
```

