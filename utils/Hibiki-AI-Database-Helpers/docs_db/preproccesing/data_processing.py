import subprocess
import os
import sys

def run_script(script_name):
    script_path = os.path.join("Data_Preprocessing", script_name)
    print(f"Running script: {script_path}")
    try:
        result = subprocess.run([sys.executable, script_path], check=True, text=True, capture_output=True)
        print(f"Output:\n{result.stdout}")
    except subprocess.CalledProcessError as e:
        print(f"Error occurred while running {script_name}:\n{e.stderr}")
        exit(1)

#Basically runs all the needs scripts to clean/convert the pdfs to embeddings
def main():
    run_script("pdf_to_text.py")
    run_script("create_embeddings.py")
    run_script("inspect_embeddings.py")

if __name__ == "__main__":
    main()
