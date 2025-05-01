'''
このファイルには、主に外部ファイルの書き込みと読み込みを行う関数群が入っています。

'''
import os
import csv
import pickle


def load_data_from_pickle(file_name, use_google_drive=True):
    """
    Google Driveまたはローカルからデータをロードする関数。

    Args:
        file_name (str): ロードするファイル名（拡張子を含む）.
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.

    Returns:
        object: ロードされたデータ。
    """
    if use_google_drive:
        from google.colab import drive # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        print(f"{file_name} を読み込みました。")
        return data
    except FileNotFoundError:
        print(f"Error: ファイル '{file_path}' が見つかりません。")
        return None

def save_data_to_pickle(data, file_name, use_google_drive=True):
    """データをpickleファイルに保存する関数

    Args:
        data (Any): 保存するデータ
        file_name (str): ファイル名（拡張子を含む）
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.
    """
    if use_google_drive:
        from google.colab import drive # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"{file_name} にデータを保存しました。")
    except Exception as e:
        print(f"Error: データの保存に失敗しました - {e}")


def export_coordinates_status(development_data, output_file="coordinates_status.csv"):
    """
    development_dataの各面について、coordinatesが存在するかどうかをCSVに出力する関数。

    Args:
        development_data (dict): 展開図のデータ。
        output_file (str): 出力するCSVファイル名（デフォルトは "coordinates_status.csv"）。
    """
    # ヘッダーを定義
    fieldnames = ["face_index", "has_coordinates"]

    # CSVファイルに書き込み
    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()  # ヘッダーを書き込む

        # 各面のcoordinatesの存在状況を記録
        for face_index, face_data in development_data.items():
            has_coordinates = "Yes" if "coordinates" in face_data and face_data["coordinates"] else "No"
            writer.writerow({"face_index": face_index, "has_coordinates": has_coordinates})

    print(f"coordinatesの存在状況を '{output_file}' に保存しました。")