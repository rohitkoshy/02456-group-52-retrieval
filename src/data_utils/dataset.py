from src.data_utils.document import Document

class DocumentDataset:
    def __init__(self, documents: list[dict]) -> None:
        self.documents: list[Document] = self.__BuildDocuments(documents)
        
    def __BuildDocuments(self, documents):
        as_list = lambda t: [t] if isinstance(t, str) else t
        return list({
            _id: Document(text=text, _id=_id)
            for entries in documents
            for text, _id in zip(as_list(entries['text']), entries['document_id'])
        }.values())
        
    def GetDocuments(self) -> list[Document]:
        return self.documents

    def AddDocuments(self, documents):
        new_documents = DocumentDataset(documents).GetDocuments()
        existing_ids = {document.GetId() for document in self.documents}

        # In case the dataset has repeated docs
        unseen_documents = [
            document
            for document in new_documents
            if document.GetId() not in existing_ids
        ]

        self.documents.extend(unseen_documents)
        return unseen_documents