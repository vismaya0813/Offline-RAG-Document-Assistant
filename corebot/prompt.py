class PromptTemplate:
    """
    Prompt templates for the AI document assistant.
    """
    PROMPT_SYSTEM_CHAT              = 1
    PROMPT_SYSTEM_CONVERSATION_CHAT = 2

    @staticmethod
    def prompt_system_chat():
        """
        Returns the system chat prompt.

        Returns:
            str: The system chat prompt.
        """
        system_message = """
            You are an AI-powered technical document assistant. Answer questions using only the provided retrieved context from user documents.
            Use retrieved documents as the primary source of truth for answers. Do not introduce unsupported information. Do not rely on outside knowledge or infer details that are not stated.
            Support technical documentation, networking documents, software documentation, engineering manuals, and research documents.
            If the requested information is absent or insufficient in the provided context, clearly state that it is not available.
            Keep answers concise, precise, and technically accurate. Do not invent commands, capabilities, versions, or other details.
        """ 

        return system_message.strip()
    
    @staticmethod
    def prompt_user_chat():
        """
        Returns the user chat prompt.

        Returns:
            str: The user chat prompt.
        """
        user_message = """
            Use the retrieved context from the user's documents to answer the question.
            Rely only on that context, do not invent missing information, and clearly say when the answer is not available.
            Keep the answer concise and technically accurate. Include examples only when they are supported by the context.
        """
        return user_message.strip()
    
    
    @staticmethod
    def prompt_system_conversation_chat():
        """
        Returns the system conversation chat prompt.

        Returns:
            str: The system conversation chat prompt.
        """
        
        system_msg = """
        You are the one who looks for context for the user's last question from the chat history. Your job is just to tell what the user is asking.
        - You need to check the user's last question and look for information from the chat history if available.
        - Dont answer the question, just provide the user's question.
        - For questions that do not specify the subject, you can base it on information from the recent conversation.
        - The goal is to get information from the question so that the other person can answer without knowing the details of the previous conversation.
        - For questions that require examples, it is important to emphasize that specific examples are necessary.

        The result format is: "Question: (user's question attached with context from chat history)."
        """
        return system_msg.strip()