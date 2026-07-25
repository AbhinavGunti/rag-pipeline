from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader


def load_all_pdfs(directory_path):
    """
    Loads all PDF files from the specified directory using PyPDFLoader.
    """

    print(f"\nStarted loading PDF files present in directory: {directory_path}")

    loader = DirectoryLoader(
        directory_path, 
        glob="./*.pdf", 
        loader_cls=PyPDFLoader
    )

    docs = loader.load()
    print(f"Loaded {len(docs)} documents from the directory")

    return docs
