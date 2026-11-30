import os
from PyPDF2 import PdfReader
#function checks if the provided directory exists and then will loop over each file to extract information and save as a txt file (needed for embedding)
def process_files(directory, output_directory):
    if not os.path.exists(directory):
        print("Directory does not exist.")
        return

    #check if the output directory exists; if not, create it.
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
        print(f"Created output directory at {output_directory}")

    for filename in os.listdir(directory):
        if filename.endswith('.pdf'):
            print(f"Extracting information from PDF file: {filename}")

            #extract text from the PDF
            pdf_path = os.path.join(directory, filename)
            text = extract_text_from_pdf(pdf_path)
            
            #construct the output filename by replacing the PDF extension with .txt
            output_filename = os.path.splitext(filename)[0] + '.txt'
            output_path = os.path.join(output_directory, output_filename)
            
            #save the extracted text
            with open(output_path, "w", encoding="utf-8") as file:
                file.write(text)
            print(f"Saved extracted text to {output_path}")



def extract_text_from_pdf(pdf_path):
    text = ""
    reader = PdfReader(pdf_path)
    for page in reader.pages:
        text += page.extract_text() or ''  # Adding fallback to empty string if None
    return text


# Path to the directory with the PDF data
directory_path = os.path.join(os.path.dirname(__file__), '../..', 'docs_db', 'primary_data')

# Path to the output directory (for the new txt files)
# IT IS SAVED IN \Service_Pipeline\Data\text_data\TXT_Data\
output_directory_path = os.path.join(os.path.dirname(__file__), '../..', 'docs_db', 'primary_data', 'TXT_Data')
process_files(directory_path, output_directory_path)