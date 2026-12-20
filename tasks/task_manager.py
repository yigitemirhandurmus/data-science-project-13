import warnings
import numpy as np
import requests


# 1) CSV dosyasını NumPy ile oku
# NumPy kullanarak CSV dosyasını oku. İlk satır başlık, diğer satırlar veri.
# Input: "data/characters.csv"
# Output: np.ndarray
def read_character_data(file_path: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        data = np.genfromtxt(
            file_path,
            delimiter=",",
            dtype=str,
            skip_header=1,
            comments=None,
            encoding="utf-8",
            filling_values="",
            autostrip=True,
        )
    if data.size == 0:
        return np.empty((0, 0), dtype=str)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return data


# 2) Veri kümesinden eksik değerleri temizle
# None, boş string ("") veya "NaN" gibi eksik veri olan satırları çıkar.
# Input:
# [
#     ['Johnny', 'Rocker'],
#     ['V', None],
#     ['T-Bug', '']
# ]
# Output:
# [
#     ['Johnny', 'Rocker']
# ]
def clean_missing_data(data: np.ndarray):
    arr = np.asarray(data, dtype=object)
    if arr.size == 0:
        return np.empty((0, arr.shape[1] if arr.ndim == 2 else 0), dtype=str)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    missing_tokens = {"", "nan", "none", "null"}

    def is_missing(value) -> bool:
        if value is None:
            return True
        if isinstance(value, (float, np.floating)) and np.isnan(value):
            return True
        return str(value).strip().lower() in missing_tokens

    valid_rows = [row for row in arr if not any(is_missing(cell) for cell in row)]
    if not valid_rows:
        return np.empty((0, arr.shape[1]), dtype=str)
    return np.array(valid_rows, dtype=str)


# 3) Sadece belirli bir karakter sınıfına (örneğin "Netrunner") ait kayıtları döndür
# Belirtilen sınıfa sahip karakterleri getir.
# Input:
# [
#     ['Johnny', 'Rocker'],
#     ['V', 'Solo'],
#     ['T-Bug', 'Netrunner']
# ], 'Netrunner'
# Output: [['T-Bug', 'Netrunner']]
def filter_by_class(data: np.ndarray, class_name: str):
    arr = np.asarray(data, dtype=object)
    if arr.size == 0:
        return np.empty((0, arr.shape[1] if arr.ndim == 2 else 0), dtype=str)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    target = str(class_name).strip().lower()
    mask = [
        row[1] is not None and str(row[1]).strip().lower() == target
        for row in arr
    ]
    filtered = arr[mask]
    if filtered.size == 0:
        return np.empty((0, arr.shape[1]), dtype=str)
    return filtered.astype(str)


# 4) Karakter isimlerinden uzun olanları bul (örneğin 10 harften uzun)
# İsmi 10 harften uzun karakterleri bul.
# Input:
# [
#     ['JohnnySilverhand', 'Rocker'],
#     ['V', 'Solo']
# ]
# Output:
# ['JohnnySilverhand']
def get_long_names(data: np.ndarray):
    arr = np.asarray(data, dtype=object)
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    return [
        str(row[0]).strip()
        for row in arr
        if row[0] is not None and len(str(row[0]).strip()) > 10
    ]


# 5) İsimleri büyük harfe çevir ve yeniden döndür
# Tüm karakter isimlerini büyük harfe çevir (in-place ya da yeni dizi).
# Input:
# [
#     ['v', 'Solo'],
#     ['t-bug', 'Netrunner']
# ]
# Output:
# [
#     ['V', 'Solo'],
#     ['T-BUG', 'Netrunner']
# ]
def uppercase_names(data: np.ndarray):
    arr = np.array(data, dtype=object, copy=True)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    arr[:, 0] = [str(name).upper() if name is not None else name for name in arr[:, 0]]
    if all(isinstance(cell, str) for cell in arr.ravel()):
        return arr.astype(str)
    return arr


# 6) Sahte bir API'den karakter bilgilerini al
# Verilen URL'e GET isteği at ve response döndür.
# Kullanabileceğin örnek urller:
# https://dummyjson.com/users
# https://jsonplaceholder.typicode.com/users
# https://rickandmortyapi.com/api/character
# Output: requests.Response objesi (status_code + JSON data içeren)
def fetch_character_api_data(api_url: str):
    return requests.get(api_url)


# 7) API yanıtının geçerli olup olmadığını kontrol et (status code 200 mü?)
# API yanıtı başarılı mı? (status code 200 mü?)
# Input: requests.Response
# Output: True ya da False
def validate_api_response(response: requests.Response):
    return bool(response is not None and response.status_code == 200)


# 8) API’den gelen JSON verisinden "name" alanlarını çek
# Amaç: JSON'dan name alanlarını bir listeye çıkar.
# Input:
# {
#   "users": [
#     {"id": 1, "name": "V"},
#     {"id": 2, "name": "Johnny"}
#   ]
# }
# Output: ['V', 'Johnny']
def extract_names_from_api(json_data: dict):
    if isinstance(json_data, dict):
        if isinstance(json_data.get("users"), list):
            items = json_data["users"]
        elif isinstance(json_data.get("results"), list):
            items = json_data["results"]
        else:
            items = []
    elif isinstance(json_data, list):
        items = json_data
    else:
        return []

    names = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("name") is not None:
            names.append(str(item["name"]))
        elif "firstName" in item:
            full_name = f"{item.get('firstName') or ''} {item.get('lastName') or ''}".strip()
            if full_name:
                names.append(full_name)
    return names


# 9) Bir string içindeki özel karakterleri temizle (örneğin: %, $, ! vs.)
# String içindeki özel karakterleri temizle (sadece harf ve rakamlar kalsın)
# Input: "Hello@Cyber#punk!"
# Output: "HelloCyberpunk"
def clean_special_characters(s: str):
    if s is None:
        return ""
    return "".join(ch for ch in str(s) if ch.isalnum())


# 10) Dosyadan gelen verileri ve API'den gelenleri birleştir
# Amaç: Dosyadan gelen veriler ile API'den gelen name verilerini birleştirip liste olarak döndür.
# Input:
# local_data = np.array([
#     ['Johnny', 'Rocker']
# ])
# api_names = ['V', 'T-Bug']
# Output:
# [
#     ['Johnny', 'Rocker'],
#     ['V', 'API'],
#     ['T-Bug', 'API']
# ]
def merge_local_and_api_data(local_data: np.ndarray, api_names: list):
    if local_data is None:
        merged = []
    elif isinstance(local_data, np.ndarray):
        merged = local_data.tolist() if local_data.size > 0 else []
    else:
        merged = [list(row) for row in local_data]

    for name in api_names:
        merged.append([name, "API"])
    return merged
