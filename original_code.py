# Import the PyTorch library, which is a popular open-source machine learning library,
# useful for tensor computations and deep learning
import torch

# Import the 're' library, which allows us to work with regular expressions, useful for text processing
import re

# Import the Hugging Face Transformers library, which provides pre-trained NLP models
# and tokenizers for tasks like question-answering
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

# Import typing annotations for better code readability and type hinting
from typing import List, Tuple

# Import the ThreadPoolExecutor, which allows us to run multiple tasks concurrently,
# speeding up the processing of chunks
from concurrent.futures import ThreadPoolExecutor

# Import the 'os' library, which provides a way to interact with the operating system,
# like creating directories and handling file paths
import os


# The sanitize_text function takes a text as input and returns a sanitized version of it,
# removing non-ASCII characters and extra spaces
def sanitize_text(text: str) -> str:
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)  # Remove non-ASCII characters
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with single space
    text = re.sub(r'\n+', '\n', text)  # Replace multiple newlines with single newline
    return text.strip()


# The load_chunks function takes a file path and optional chunk size as input,
# and returns a list of sanitized chunks
def load_chunks(file_path: str, chunk_size: int = 512) -> List[str]:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Extract the book title and create a directory to store processed chunks
    book_title = os.path.splitext(os.path.basename(file_path))[0]
    book_dir = os.path.join("books-processed", book_title)
    if not os.path.exists(book_dir):
        os.makedirs(book_dir)

    sanitized_chunks = []
    for i, start_idx in enumerate(range(0, len(text), chunk_size)):
        end_idx = start_idx + chunk_size
        chunk = text[start_idx:end_idx]
        # Sanitize the text chunk, removing non-ASCII characters and extra spaces
        sanitized_chunk = sanitize_text(chunk)
        if sanitized_chunk:
            sanitized_chunks.append(sanitized_chunk)
            file_path = os.path.join(book_dir, f"chunk_{i}.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(sanitized_chunk)

    return sanitized_chunks


# The answer_question function takes a query, context, tokenizer, model, and device as input,
# and returns the answer and its score as output
def answer_question(query: str, context: str, tokenizer, model, device) -> Tuple[str, float]:
    # The tokenizer encodes the query and context into the format expected by the model, while also handling
    # truncation and padding
    inputs = tokenizer(
        query,
        context,
        return_tensors='pt',
        truncation=True,
        max_length=512,
        padding=True,
        stride=128
    )
    # Move the inputs to the device (CPU or GPU) for faster computation
    inputs = inputs.to(device)
    # Run the model with the encoded inputs, getting the start and end logits for the answer
    outputs = model(**inputs)
    start_scores, end_scores = outputs.start_logits, outputs.end_logits
    # Find the highest-scoring start and end positions
    start_positions = torch.argmax(start_scores)
    end_positions = torch.argmax(end_scores) + 1

    # If the start position is before or equal to the end position, we have a valid answer
    if start_positions <= end_positions:
        answer_text = tokenizer.decode(inputs["input_ids"][0][start_positions:end_positions], skip_special_tokens=True)
        answer_score = start_scores[0, start_positions].item()
    else:
        answer_text = ""
        answer_score = float('-inf')

    return answer_text, answer_score


# The process_chunk function takes a chunk, question, tokenizer, model, and device as input,
# and returns the answer and its score
def process_chunk(chunk: str, question: str, tokenizer, model, device) -> Tuple[str, float]:
    answer, score = answer_question(question, chunk, tokenizer, model, device)
    return answer, score


# The find_answer_in_chunks function takes a question, list of sanitized chunks,
# tokenizer, model, and device as input, and returns a list of answers and scores
def find_answer_in_chunks(
        question: str, sanitized_chunks: List[str], tokenizer, model, device) -> List[Tuple[str, float]]:
    with ThreadPoolExecutor() as executor:
        chunk_args = [(chunk, question, tokenizer, model, device) for chunk in sanitized_chunks]
        results = list(executor.map(lambda args: process_chunk(*args), chunk_args))

    # Uncomment to see ALL the answers returned above a certain rank, > 0 for everything
    # for i, result in enumerate(results):
    #     if len(result[0]) > 3.0:
    #         print(f"Chunk {i} potential answer: {result[0]} (score: {result[1]})")

    return results


# The get_best_answer function takes a list of answers and scores, and an optional number
# of top answers to return, then returns the best answer or a concatenation of top answers
def get_best_answer(answers: List[Tuple[str, float]], top_n: int = 3) -> str:
    if not answers:
        return "Answer not found"

    filtered_answers = [answer for answer in answers if len(answer[0]) > 0]
    if not filtered_answers:
        return "Answer not found"

    sorted_answers = sorted(filtered_answers, key=lambda x: x[1], reverse=True)[:top_n]

    # Retrieve the maximum and minimum scores from the sorted
    # _answers list for later normalization
    max_score = sorted_answers[0][1]
    min_score = sorted_answers[-1][1]

    if max_score == min_score:
        return "Answer not found"

    normalized_answers = [
        (answer, (score - min_score) / (max_score - min_score))
        for answer, score in sorted_answers
    ]

    best_answer = " | ".join(
        f"{answer} ({weight * 100:.2f}%)" for answer, weight in normalized_answers
    )

    return best_answer


# The main function takes a list of model names and a book path as input,
# and runs an interactive loop for users to ask questions and receive answers
def main(main_model_names: List[str], main_book_path: str):
    sanitized_chunks = load_chunks(main_book_path)

    while True:
        question = input("-> Ask a question (type 'exit' to quit): ")

        if question.lower() == 'exit':
            break

        best_answers = []

        for model_name in main_model_names:
            print(f"Model: {model_name}")

            # Initialize the tokenizer for converting raw text into tokens suitable for the deep learning model,
            # loading a pre-trained tokenizer associated with the specified model_name and caching the tokenizer files
            tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="./models/tokenizer")

            # Initialize the model by loading a pre-trained question-answering model associated with the specified
            # model_name, and set the cache directory to store the downloaded model files
            model = AutoModelForQuestionAnswering.from_pretrained(model_name, cache_dir="./models/model")

            # Set the device to "cuda" if a GPU with CUDA support is available, leveraging its benefits for faster
            # parallel computation and improved performance, otherwise fall back to "cpu"
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device.type == "cuda":
                print(f"^ using: {torch.cuda.get_device_name(0)}")
                model.to(device)

            answers = find_answer_in_chunks(question, sanitized_chunks, tokenizer, model, device)
            best_answer = get_best_answer(answers)
            best_answers.append((model_name, best_answer))

        print("--------------------------------------------------------\n")
        print(f"Question: {question}\n")
        for model_name, answer in best_answers:
            print(f"> {model_name}\n{answer}\n")
        print("--------------------------------------------------------\n")


# The entry point of the script, which initializes the model names and book path, then calls the main function
if __name__ == '__main__':  # Windows friendly, of course
    model_names = [
        "deepset/roberta-base-squad2",
        "bert-large-uncased-whole-word-masking-finetuned-squad",
        "distilbert-base-uncased-distilled-squad",
        # Add more SQuAD model names here
    ]
    # book_path = "books/aesops-fables.txt"
    # book_path = "books/martians-keep-out.txt"
    # book_path = "books/egyptian-book-of-the-dead.txt"
    book_path = "books/war-and-peace.txt"
    main(model_names, book_path)