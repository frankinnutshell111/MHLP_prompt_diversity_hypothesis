import json
import re

def remove_dollar_signs(s):
    return s.replace('$', '')

def remove_backslashes(s):
    return re.sub(r'\\(?!n)', '', s)

def append_to_jsonl(file_path, data):
    with open(file_path, 'a') as f:
        json.dump(data, f)
        f.write('\n') 

problem = "There are $8!= 40320$ eight-digit positive integers that use each of the digits $1, 2, 3, 4, 5, 6, 7, 8$ exactly once. Let $N$ be the number of these integers that are divisible by $22$. Find the difference between $N$ and $2025$."
answer = "279"

data = {"problem" : remove_backslashes(remove_dollar_signs(problem)), "answer" : answer}

file_path = "aime_test.jsonl"

append_to_jsonl(file_path, data)



