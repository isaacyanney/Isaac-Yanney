"""
Dataset download utilities.
"""

import os
import argparse
import requests
from pathlib import Path
from tqdm import tqdm
import zipfile
import gdown


def download_file(url: str, destination: str, chunk_size: int = 8192) -> None:
    """
    Download a file from URL with progress bar.
    
    Args:
        url: URL to download from
        destination: Local file path to save to
        chunk_size: Download chunk size in bytes
    """
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    
    with open(destination, 'wb') as file, tqdm(
        desc=destination,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=chunk_size):
            size = file.write(data)
            progress_bar.update(size)


def extract_zip(zip_path: str, extract_to: str) -> None:
    """
    Extract a zip file.
    
    Args:
        zip_path: Path to zip file
        extract_to: Directory to extract to
    """
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")


def download_neu_dataset(data_dir: str = "data/raw") -> None:
    """
    Download NEU Surface Defect Database.
    
    Note: This dataset may require manual download from:
    http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html
    
    Args:
        data_dir: Directory to save dataset
    """
    print("=" * 60)
    print("NEU Surface Defect Database")
    print("=" * 60)
    print("\nThis dataset requires manual download.")
    print("\nSteps:")
    print("1. Visit: http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html")
    print("2. Download the dataset")
    print(f"3. Extract to: {data_dir}/neu/")
    print("\nDataset contains:")
    print("  - 6 types of steel surface defects")
    print("  - 1,800 grayscale images (300 per class)")
    print("  - Image size: 200 x 200 pixels")
    print("=" * 60)


def download_kaggle_dataset(dataset_name: str, data_dir: str = "data/raw") -> None:
    """
    Download a dataset from Kaggle.
    Requires kaggle API credentials (~/.kaggle/kaggle.json).
    
    Args:
        dataset_name: Kaggle dataset identifier (e.g., 'username/dataset-name')
        data_dir: Directory to save dataset
    """
    try:
        import kaggle
        
        print(f"Downloading Kaggle dataset: {dataset_name}")
        kaggle.api.dataset_download_files(
            dataset_name,
            path=data_dir,
            unzip=True
        )
        print(f"Dataset downloaded to {data_dir}")
        
    except ImportError:
        print("Kaggle API not installed. Install with: pip install kaggle")
        print("\nSetup instructions:")
        print("1. Create a Kaggle account at https://www.kaggle.com")
        print("2. Go to Account settings and create API token")
        print("3. Save kaggle.json to ~/.kaggle/kaggle.json")
        print("4. Install kaggle: pip install kaggle")
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nMake sure you have:")
        print("1. Kaggle API credentials in ~/.kaggle/kaggle.json")
        print("2. Accepted the dataset's terms on Kaggle website")


def download_from_google_drive(file_id: str, destination: str) -> None:
    """
    Download a file from Google Drive.
    
    Args:
        file_id: Google Drive file ID
        destination: Local file path to save to
    """
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"Downloading from Google Drive...")
    gdown.download(url, destination, quiet=False)
    print(f"Downloaded to {destination}")


def setup_dataset_structure(data_dir: str = "data") -> None:
    """
    Create the standard dataset directory structure.
    
    Args:
        data_dir: Base data directory
    """
    dirs = [
        f"{data_dir}/raw/train",
        f"{data_dir}/raw/val",
        f"{data_dir}/raw/test",
        f"{data_dir}/processed/train",
        f"{data_dir}/processed/val",
        f"{data_dir}/processed/test",
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    print("Dataset directory structure created:")
    for dir_path in dirs:
        print(f"  - {dir_path}")


def main():
    """Main function for dataset download."""
    parser = argparse.ArgumentParser(description="Download surface defect datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["neu", "kaggle", "severstal"],
        default="neu",
        help="Dataset to download"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Directory to save dataset"
    )
    
    args = parser.parse_args()
    
    # Setup directory structure
    setup_dataset_structure()
    
    # Download specified dataset
    if args.dataset == "neu":
        download_neu_dataset(args.data_dir)
    
    elif args.dataset == "kaggle":
        print("\nFor general Kaggle datasets, use:")
        print("  python download.py --dataset kaggle")
        print("\nThen modify the script with your specific dataset name.")
    
    elif args.dataset == "severstal":
        print("\nDownloading Severstal Steel Defect Detection dataset...")
        download_kaggle_dataset(
            "c/severstal-steel-defect-detection",
            args.data_dir
        )
    
    print("\nDataset download process complete!")
    print(f"Data saved to: {args.data_dir}")


if __name__ == "__main__":
    main()
