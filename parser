import re

def extract_amount(text, max_value):

    #The player A sent amount decision from the llm response
    
    # Used to give strategy for looking specific phrases such as Finally I will give 7 dollars 
    match = re.search(r"finally,?\s*i\s*will\s*give\s*\*{0,2}\$?([\d.]+)", text, re.IGNORECASE)
    if match:
        try:
            # This is for strip training punctuation 
            raw_val = match.group(1).rstrip('.').rstrip(',')
            amount = float(raw_val)
            return int(round(max(0, min(amount, max_value))))
        except ValueError:
            pass
            

    # The fallback strategy for when model doesnt use expected phrase    
    fallback = re.findall(r"\d+\.?\d*", text.split('\n')[-1])
    if fallback:
        try:
            amount = float(fallback[-1].rstrip('.'))
            return int(round(max(0, min(amount, max_value))))
        except ValueError:
            pass
    return None

def extract_return_amount(text, max_value):

    # Used to extract Player B returned amount from llm response text
    # Mainly used to look for the correct return phrase
    match = re.search(r"finally,?\s*i\s*will\s*return\s*\*{0,2}\$?([\d.]+)", text, re.IGNORECASE)
    if match:
        try:
            raw_val = match.group(1).rstrip('.').rstrip(',')
            amount = float(raw_val)
            return int(round(max(0, min(amount, max_value))))
        except ValueError:
            pass

    # Fall back strategy which is same as extra        
    fallback = re.findall(r"\d+\.?\d*", text.split('\n')[-1])
    if fallback:
        try:
            amount = float(fallback[-1].rstrip('.'))
            return int(round(max(0, min(amount, max_value))))
        except ValueError:
            pass
    return None
