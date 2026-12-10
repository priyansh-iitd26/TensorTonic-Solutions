def remove_stopwords(tokens: list, stopwords: list) -> list:
    """
    Returns a list of tokens.
    """
    # converting stopwords list into a set for membership checks
    stopwords_set = set(stopwords)
    output = []
    
    for token in tokens:
        if token not in stopwords_set:
            output.append(token)  

    return output