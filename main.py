import pandas as pd
import numpy as np

# Load dataset
dataset = pd.read_csv(
    'playtennis.csv',
    names=['outlook', 'temperature', 'humidity', 'wind', 'class']
)

# Entropy function
def entropy(target_col):
    elements, counts = np.unique(target_col, return_counts=True)
    entropy_value = np.sum([
        (-counts[i] / np.sum(counts)) * 
        np.log2(counts[i] / np.sum(counts))
        for i in range(len(elements))
    ])
    return entropy_value

# Information Gain function
def InfoGain(data, split_attribute_name, target_name="class"):
    total_entropy = entropy(data[target_name])
    
    vals, counts = np.unique(data[split_attribute_name], return_counts=True)
    
    weighted_entropy = np.sum([
        (counts[i] / np.sum(counts)) *
        entropy(
            data.where(data[split_attribute_name] == vals[i])
            .dropna()[target_name]
        )
        for i in range(len(vals))
    ])
    
    information_gain = total_entropy - weighted_entropy
    return information_gain

# ID3 Algorithm
def ID3(data, originaldata, features, target_attribute_name="class", parent_node_class=None):
    
    # If all target values are same → return that value
    if len(np.unique(data[target_attribute_name])) <= 1:
        return np.unique(data[target_attribute_name])[0]
    
    # If dataset is empty → return most common target value
    elif len(data) == 0:
        return np.unique(
            originaldata[target_attribute_name]
        )[np.argmax(
            np.unique(
                originaldata[target_attribute_name],
                return_counts=True
            )[1]
        )]
    
    # If no features left → return parent node class
    elif len(features) == 0:
        return parent_node_class
    
    else:
        parent_node_class = np.unique(
            data[target_attribute_name]
        )[np.argmax(
            np.unique(
                data[target_attribute_name],
                return_counts=True
            )[1]
        )]
        
        # Calculate information gain for each feature
        item_values = [
            InfoGain(data, feature, target_attribute_name)
            for feature in features
        ]
        
        # Best feature
        best_feature_index = np.argmax(item_values)
        best_feature = features[best_feature_index]
        
        tree = {best_feature: {}}
        
        # Remove best feature
        features = [i for i in features if i != best_feature]
        
        # Create subtree
        for value in np.unique(data[best_feature]):
            sub_data = data.where(
                data[best_feature] == value
            ).dropna()
            
            subtree = ID3(
                sub_data,
                originaldata,
                features,
                target_attribute_name,
                parent_node_class
            )
            
            tree[best_feature][value] = subtree
        
        return tree

# Build the tree
tree = ID3(dataset, dataset, dataset.columns[:-1].tolist())

print("\nDisplay Tree\n", tree)
