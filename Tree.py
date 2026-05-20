import json
with open(r"C:\Users\srina\Downloads\infinity_war.json") as g:
    givendata=json.load(g)
##Filling the data into a tree called tnodes
tnodes={}
for node in givendata:
    tnodes[node["node_id"]]=node
    tnodes[node["node_id"]]["children"]=[]
for node in givendata:
    parent=node["parent_id"]
    if parent is not None:
        tnodes[parent]["children"].append(tnodes[node["node_id"]])
##Accessing the node-id's and required node contents
for nodeid, node in tnodes.items():
    print(nodeid)
for child in tnodes["loc_3"]["children"]:
    print(child["title"])
##Converting the text into vector-form using a sentencetransformer
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
for node in tnodes.values():
    combined_text = node["title"] + " " + node["text_content"]
    node["embedding"] = model.encode(combined_text)
##Providing input (Change the 'query' here to change the input)
query="How did groot help Thor"
embedded_query=model.encode(query)
##Using cosine similarity of vectors to score each vector based on their similarity with the given query
import numpy as np
vec_a=embedded_query
for node in tnodes.values():
    vec_b=node["embedding"]
    node["score"]= np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
for node_id, node in tnodes.items():
    print(node_id,":", round(node["score"], 4))
##Finding the best node
best_node = max(tnodes.values(), key=lambda node: node["score"])
##Building a path from root-node to the best node
context_path = []
current_id = best_node["node_id"]
while current_id is not None:
    context_path.append(current_id)
    current_id = tnodes[current_id]["parent_id"]
context_path.reverse()
context_path.pop()
##Accessing the nodes further connected to the best matching node
def get_descendants(node_id):
    result = []
    for child in tnodes[node_id]["children"]:
        result.append(child["node_id"])
        result.extend(get_descendants(child["node_id"]))
    return result
descendants = get_descendants(best_node["node_id"])
##Printing the final output
print("Context path :", context_path)
print("For further reading :", descendants)
print("Final result !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
print("QUERY:", query)
print("The most relevant node is:", best_node["title"])
print("Similarity score of this node is:", best_node["score"])
print("Relevant ancestor nodes are:")
for node_id in context_path:
    node = tnodes[node_id]
    print( node_id, ":", node["title"])
if descendants==[]:
    print("Already at leaf-level")
else :
    print("The nodes within the required node are:")
    for node_id in descendants:
        node=tnodes[node_id]
        print(node_id, ":", node["title"])