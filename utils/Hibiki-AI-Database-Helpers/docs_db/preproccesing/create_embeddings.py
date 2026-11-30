import re
import json
import pickle
import os
import argparse
from pathlib import Path

#NOTES:
#Chunks a persona's interview transcripts into question-and-answer exchanges and embeds them.
#Nothing here is specific to one persona. Everything comes from the persona's persona_meta.json,
#which the Workspace setup page writes:
#  - "transcripts": the folder of raw .txt transcripts (relative to the repo root)
#  - "speakers": which transcript labels are the persona, the interviewer, and anyone else
#  - "name": used to remove page footers ("12 HIRASUNA") and a title line at the top of a transcript
#Each file's citation, format, and the order files are read in come from sources.json in the transcripts
#folder: [{"file": "...txt", "source": "citation", "format": "interview"}, ...]. Formats:
#  - "interview" (default): each interviewer question is kept with the answers that follow it
#  - "speech": a talk, lecture, or panel; chunks follow speaker turns, long turns are split
#Files it doesn't list are read afterwards as interviews, cited by their file name.


MAX_CHUNK_SIZE = 2000  # This is the maximum size we will allow a Q&A chunk to be. If it is longer, it is split and labeled a continutation (the question is also repeated).
TARGET_CHUNK_SIZE = 1500  #If a chunk is split, any resulting chunks can not be longer than this. EX: chunk one is split into chunk one and two, this ensures chunk two is not more than 1500 characters. If it is, a chunk three is created, etc.

# utils/Hibiki-AI-Database-Helpers/docs_db/preproccesing/ -> the repo root
SPEECH_CHUNK_SIZE = 1000  # For speech transcripts: if a speaker speaks for more than 1000 characters, it is split into multiple chunks labeled with the speaker name and that it is a continuation.
FORMATS = ("interview", "speech")

REPOS_ROOT = Path(__file__).resolve().parents[4]
SERVICE_DATA = REPOS_ROOT / "service" / "data"

_model = None


def get_model():
    #Loaded on first use so chunking (and its tests) doesn't need the embedding model.
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        # The model the Service searches with, at the same version (service/config/config.yaml).
        _model = SentenceTransformer("all-MiniLM-L6-v2", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    return _model


# PERSONA SETTINGS ###############################################################################################

def load_persona_meta(persona):
    with open(SERVICE_DATA / persona / "persona_meta.json", "r", encoding="utf-8") as f:
        return json.load(f)


def default_persona():
    #The persona the Service is configured for, so running this script with no arguments still works.
    import yaml
    with open(REPOS_ROOT / "service" / "config" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["persona_setup"]["persona_name"]


def resolve(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPOS_ROOT / p


def transcript_files(folder):
    #(path, citation, format) for files listed in sources.json first, in its order, then any other .txt files by name.
    folder = Path(folder)
    sources_path = folder / "sources.json"
    listed = json.loads(sources_path.read_text(encoding="utf-8")) if sources_path.exists() else []
    order = [(folder / entry["file"], entry["source"], entry.get("format", "interview")) for entry in listed]
    for path, _, fmt in order:
        if fmt not in FORMATS:
            raise ValueError(f"{path.name}: unknown format {fmt!r} in sources.json (use one of {', '.join(FORMATS)})")
    seen = {path.name for path, _, _ in order}
    order += [(path, path.name, "interview") for path in sorted(folder.glob("*.txt")) if path.name not in seen]
    return order


def label_count(label, text):
    return len(re.findall(r"(?<!\w)" + re.escape(label) + r"\s*:", text))


#Speaker labels for one transcript: only the labels from persona_meta.json that actually appear in it.
#Interviewer turns start a new chunk; response turns (the persona, and anyone else who answers) are
#appended to the current chunk with their labels kept, so downstream code can tell who said what.
def labels_for_file(transcript, speakers):
    present = lambda role: [l for l in speakers.get(role, []) if label_count(l, transcript)]  # noqa: E731
    persona, other = present("persona"), present("other") + present("unknown")
    responses = persona + other
    most_used = lambda labels: max(labels, key=lambda l: label_count(l, transcript)) if labels else None  # noqa: E731
    return {
        "interviewer": present("interviewer"),
        "responses": responses,
        # The persona's usual label here, used to relabel an answer that continues into a new chunk.
        "persona": most_used(persona) or most_used(responses),
    }


# FUNCTIONS FOR INTERVIEW TXT BELOW ###############################################################################################

def process_text_file(file_path, speakers, name):
    last_name = name.split()[-1].upper() if name.split() else ""
    transcript = text_to_clean_text(file_path, last_name)
    labels = labels_for_file(transcript, speakers)
    if not labels["interviewer"] and not labels["responses"]:
        return plain_chunks(transcript)
    transcript = label_opening_question(transcript, labels, name.upper())
    return extract_dialogue(transcript, labels)


#Some transcripts open with the interviewer's first question before any speaker label. If the first
#label is an answer, that opening text is the interviewer's question: label it so it is not dropped.
#If the first label is the interviewer's, the opening text is a header (title, date) and is dropped.
def label_opening_question(transcript, labels, title):
    all_labels = sorted(labels["interviewer"] + labels["responses"], key=len, reverse=True)
    first = re.search(r"(?<!\w)(" + "|".join(map(re.escape, all_labels)) + r"):", transcript)
    if not first or first.group(1) not in labels["responses"] or not labels["interviewer"]:
        return transcript
    opening = re.sub(r"^\s*" + re.escape(title) + r"\s*", "", transcript[:first.start()]) if title else transcript[:first.start()]
    if not opening.strip():
        return transcript
    interviewer = max(labels["interviewer"], key=lambda l: label_count(l, transcript))
    return f"{interviewer}: {opening.strip()} {transcript[first.start():]}"


#This cleans the TXT file a bit, it removes the page footers/numbers as well as unnecessary newlines (but it preserves paragraphs).
def text_to_clean_text(file_path, last_name):
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    cleaned_text = re.sub(r"\b\d+\s+" + re.escape(last_name) + r"\b", "", text) if last_name else text
    cleaned_text = re.sub(r"(?<!\n)\n(?!\n)", " ", cleaned_text)
    cleaned_text = re.sub(r"\n{2,}", "\n\n", cleaned_text)

    return cleaned_text


#Finds where to cut text that is too long: the first sentence end (period, question mark or exclamation
#mark) at or after TARGET_CHUNK_SIZE, or TARGET_CHUNK_SIZE itself if there is none.
def split_point(text):
    for i in range(TARGET_CHUNK_SIZE, len(text)):
        if text[i] in ".?!":
            return i + 1
    return TARGET_CHUNK_SIZE


#When chunks need to be split, this ensures that it is split at a punctuation mark (not a comma).
#Also, repeates the intial question and labels it a continuation
def split_large_chunk(chunk, labels):
    if len(chunk) <= MAX_CHUNK_SIZE: #if the chunk is less, no need to split.
        return [chunk]

    #If we are here, the chunk is indeed too long
    split_chunks = []
    remaining_text = chunk
    persona = labels["persona"]

    #extract initial interviewer question
    first_it_question = ""
    interviewer = "|".join(map(re.escape, labels["interviewer"]))
    responses = "|".join(map(re.escape, labels["responses"]))
    match = re.match(rf"((?:{interviewer}): .*?)(?:(?:{responses}):|$)", chunk) if interviewer else None
    if match:
        first_it_question = match.group(1).strip()

    part = 0

    while len(remaining_text) > TARGET_CHUNK_SIZE:
        part += 1
        best_split = split_point(remaining_text)

        first_part = remaining_text[:best_split].strip()
        remaining_text = remaining_text[best_split:].strip()

        split_chunks.append(first_part)

        # Repeat the interviewer's question in the second (third, etc.) chunk
        if first_it_question:
            # Check who was speaking last and relabel who was speaking. It should be the persona almost all the time.
            if responses and re.match(rf"(?:{responses}):", remaining_text):
                remaining_text = f"{first_it_question} (CONTINUATION {part}): {remaining_text}"
            else:
                remaining_text = f"{first_it_question} (CONTINUATION {part}): {persona}: {remaining_text}"

    if remaining_text:  # Add last part of the chunk
        split_chunks.append(remaining_text)

    return split_chunks



#extracts the Q&A dialogue from the interview TXT
def extract_dialogue(transcript, labels, short_threshold=5):
    #we use the speaker labels in the file, this is what tells us the speaker changed so we can use this for chunking.
    #Longest labels first so "MRS. HIRASUNA" is not read as "MR. HIRASUNA".
    all_labels = sorted(labels["interviewer"] + labels["responses"], key=len, reverse=True)
    label_alt = "|".join(map(re.escape, all_labels))
    dialogue_pattern = re.compile(rf"(?<!\w)({label_alt})\s*:\s*(.+?)(?=(?<!\w)(?:{label_alt})\s*:|$)", re.DOTALL)
    dialogue_turns = dialogue_pattern.findall(transcript)

    dialogue_chunks = []
    temp_question = ""
    is_follow_up = False

    for speaker, text in dialogue_turns:
        text = text.strip()
        word_count = len(text.split())

        if speaker in labels["interviewer"]:
            #we must check that if the interviewer asked a follow up question, it is appended to the previous chunk and it should not be a new chunk (unless it is too long).
            #we do this using a threhold or looking at key words
            if is_follow_up and (word_count <= short_threshold or re.match(r"(So|Well then|Okay|And|But|So then|Which|What)", text)):
                temp_question += f"{speaker}: {text} "
            else:
                if temp_question:
                    dialogue_chunks.append({"Chunk": temp_question})
                temp_question = f"{speaker}: {text} "
            is_follow_up = False
        else:
            temp_question += f"{speaker}: {text} "
            is_follow_up = True  #we are still in a follow-up sequence

    if temp_question:
        dialogue_chunks.append({"Chunk": temp_question})

    final_chunks = []
    for chunk in dialogue_chunks:
        text = chunk["Chunk"]
        if len(text) > MAX_CHUNK_SIZE:
            split_texts = split_large_chunk(text, labels)
            final_chunks.extend([{"Chunk": part} for part in split_texts])
        else:
            final_chunks.append(chunk)

    return final_chunks


#For a transcript with no speaker labels (e.g. a speech or memoir): paragraphs are grouped into chunks of
#up to TARGET_CHUNK_SIZE characters, and a paragraph longer than MAX_CHUNK_SIZE is split at sentence ends.
def plain_chunks(text):
    chunks, current = [], ""
    for paragraph in (p.strip() for p in text.split("\n\n")):
        if not paragraph:
            continue
        while len(paragraph) > MAX_CHUNK_SIZE:
            cut = split_point(paragraph)
            if current:
                chunks.append(current)
                current = ""
            chunks.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()
        if current and len(current) + 2 + len(paragraph) > TARGET_CHUNK_SIZE:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        chunks.append(current)
    return [{"Chunk": c} for c in chunks]


#FUNCTIONS FOR SPEECH TXT BELOW #######################################################################

#For a speech, talk, or panel: chunks follow speaker turns rather than questions.
def process_speech_file(file_path, speakers):
    raw_text = extract_text_talk_file(file_path)
    labels = [l for role in ("persona", "interviewer", "other", "unknown") for l in speakers.get(role, []) if label_count(l, raw_text)]
    if not labels:
        return plain_chunks(raw_text)
    return split_text_with_speakers(raw_text, labels)


#this cleans the SPEECH txt a bit.
def extract_text_talk_file(file_path):
    """Extracts and cleans text from a speech transcript, preserving speaker labels."""
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    # remove non-verbal cues like [ Applause ], [ Music ], etc.
    cleaned_text = re.sub(r"\[\s*(Applause|Music|Laughter|Audience|Sound Effects|Chatter|Background Noise|Silence|Cheers|Booing)\s*\]", "", text, flags=re.IGNORECASE)
    # remove transcript arrows (>>)
    cleaned_text = re.sub(r">>\s*", "", cleaned_text)
    # Fix the spacing
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
    return cleaned_text



#Splits text into chunks while keeping speaker labels, ensuring punctuation is correctly placed.
def split_text_with_speakers(text, labels):
    
    chunks = []
    
    #the speaker pattern is the SPEAKER NAME: (followed by a colon)...This is our sign to start a new chunk if the speaker has changed.
    speaker_pattern = re.compile(rf"\b({'|'.join(map(re.escape, sorted(labels, key=len, reverse=True)))}):\s*")
    matches = list(speaker_pattern.finditer(text))
    
    for i, match in enumerate(matches):
        speaker = match.group(1).strip()  # Extract speaker name
        start_index = match.end()  # Get the text right after the colon
        
        # Determine the end of this speaker's section
        if i + 1 < len(matches):
            end_index = matches[i + 1].start()
        else:
            end_index = len(text)

        # Extract the speaker's section of text (without repeating speaker label)
        speaker_text = text[start_index:end_index].strip()
        speaker_text = re.sub(rf"^\s*{re.escape(speaker)}:\s*", "", speaker_text)  # Remove duplicate speaker labels

        # Split at **punctuation (.) followed by a space and a capital letter**
        split_text = re.split(r"(\. )(?=[A-Z])", speaker_text)  
        temp_sentence = ""
        continuation_count = 1  # Track continuation count for the speaker

        for j in range(0, len(split_text), 2):  
            if j + 1 < len(split_text):
                temp_sentence += split_text[j] + split_text[j + 1]  # Keep punctuation within the same chunk
            else:
                temp_sentence += split_text[j]

            if len(temp_sentence) >= SPEECH_CHUNK_SIZE:
                if continuation_count == 1:
                    chunks.append({"Chunk": f"{speaker}: {temp_sentence.strip()}"})
                else:
                    chunks.append({"Chunk": f"{speaker} (CONTINUATION: {continuation_count}): {temp_sentence.strip()}"})
                temp_sentence = ""
                continuation_count += 1

        if temp_sentence:
            if continuation_count == 1:
                chunks.append({"Chunk": f"{speaker}: {temp_sentence.strip()}"})
            else:
                chunks.append({"Chunk": f"{speaker} (CONTINUATION: {continuation_count}): {temp_sentence.strip()}"})
    
    return chunks

##################################################################################################################

#CHUNK EVERY TRANSCRIPT, THEN EMBED AND SAVE

def build_chunks(meta, transcripts_dir=None):
    folder = Path(transcripts_dir) if transcripts_dir else resolve(meta["transcripts"])
    all_chunks = []
    speakers, name = meta.get("speakers", {}), meta.get("name", "")
    for file_path, source_reference, fmt in transcript_files(folder):
        #Adds the reference for the chunks based on which file it came from.
        file_chunks = (process_speech_file(file_path, speakers) if fmt == "speech"
                       else process_text_file(file_path, speakers, name))
        for chunk in file_chunks:
            chunk["Source"] = source_reference
            all_chunks.append(chunk)
    return all_chunks


def process_and_save(all_chunks, output_pkl="context_embeddings.pkl", output_dir=None, json_dir=None):
    # base directory where the output file should be saved
    output_dir = output_dir or os.path.join(os.path.dirname(__file__), '../..', 'Primary_Database')

    # now, we actually generate embeddings for the chunks...Tuple now is (embedding, chunk text, source)
    model = get_model()
    chunks_and_embeddings = [
        (model.encode(section["Chunk"]).tolist(), section["Chunk"], section["Source"])
        for section in all_chunks
    ]

    # Ensure the output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # save embeddings (first), chunk text, and source to a pickle file
    output_path = os.path.join(output_dir, output_pkl)
    with open(output_path, "wb") as file:
        pickle.dump(chunks_and_embeddings, file)

    print(f"All data has been saved to {output_path}")

    # Also write the JSON the Service's docs DB initializer reads (same format as inspect_embeddings.py).
    if json_dir:
        os.makedirs(json_dir, exist_ok=True)
        json_path = os.path.join(json_dir, "chunks_embeddings.json")
        with open(json_path, "w", encoding="utf-8") as json_file:
            json.dump(
                [{"Embedding": json.dumps(e), "Chunk": c, "Source": s} for e, c, s in chunks_and_embeddings],
                json_file, indent=4, ensure_ascii=False,
            )
        print(f"Chunks JSON saved to {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chunk and embed a persona's transcripts.")
    parser.add_argument("--persona", help="Persona folder in service/data (default: the Service's configured persona)")
    parser.add_argument("--meta", help="Path to a persona_meta.json to use instead of the persona's")
    parser.add_argument("--output-dir", help="Folder for context_embeddings.pkl (default: Primary_Database)")
    parser.add_argument("--json-dir", help="Also write chunks_embeddings.json here")
    parser.add_argument("--dry-run", action="store_true", help="Only chunk and report; skip embeddings and saving")
    args = parser.parse_args()

    if args.meta:
        with open(args.meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = load_persona_meta(args.persona or default_persona())
    if not meta.get("transcripts"):
        raise SystemExit("persona_meta.json has no 'transcripts' folder; set it on the Workspace setup page.")
    chunks = build_chunks(meta)
    print(f"{len(chunks)} chunks from {resolve(meta['transcripts'])}")
    if not args.dry_run:
        process_and_save(chunks, output_dir=args.output_dir, json_dir=args.json_dir)
