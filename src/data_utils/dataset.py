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