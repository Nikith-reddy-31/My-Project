import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_bug_dataset(n_samples=1000):
    """
    Generate synthetic software bug prediction dataset
    """
    np.random.seed(42)
    random.seed(42)
    
    data = []
    
    # Define realistic ranges for software metrics
    for i in range(n_samples):
        # Code complexity metrics
        cyclomatic_complexity = np.random.gamma(2, 3)  # Typically 1-20
        lines_of_code = np.random.exponential(200) + 50  # 50-1000+ lines
        num_functions = max(1, int(np.random.poisson(lines_of_code / 50)))
        
        # Developer metrics
        developer_experience = np.random.exponential(3) + 0.5  # 0.5-10+ years
        code_review_score = np.random.beta(2, 1) * 10  # 0-10 scale
        
        # Testing metrics
        test_coverage = np.random.beta(3, 2) * 100  # 0-100%
        num_tests = max(0, int(np.random.poisson(num_functions * 0.8)))
        
        # Change metrics
        num_commits = np.random.poisson(5) + 1
        days_since_last_change = np.random.exponential(10)
        num_contributors = min(max(1, int(np.random.poisson(2))), 10)
        
        # File metrics
        file_size_kb = lines_of_code * 0.05 + np.random.normal(0, 5)
        file_age_days = np.random.exponential(100) + 1
        
        # Dependencies
        num_dependencies = np.random.poisson(8)
        dependency_age_avg = np.random.exponential(200)
        
        # Calculate bug probability based on realistic factors
        bug_probability = 0
        
        # Higher complexity increases bug risk
        bug_probability += min(cyclomatic_complexity / 20, 0.3)
        
        # Larger files more prone to bugs
        bug_probability += min(lines_of_code / 2000, 0.2)
        
        # Less experienced developers
        bug_probability += max(0, (3 - developer_experience) / 10)
        
        # Lower test coverage
        bug_probability += max(0, (70 - test_coverage) / 200)
        
        # Poor code review
        bug_probability += max(0, (7 - code_review_score) / 30)
        
        # Frequent changes
        bug_probability += min(num_commits / 20, 0.15)
        
        # Many contributors (communication issues)
        bug_probability += min(num_contributors / 20, 0.1)
        
        # Old dependencies
        bug_probability += min(dependency_age_avg / 1000, 0.1)
        
        # Add some randomness
        bug_probability += np.random.normal(0, 0.1)
        
        # Clamp probability
        bug_probability = max(0, min(1, bug_probability))
        
        # Determine if bug exists
        has_bug = 1 if np.random.random() < bug_probability else 0
        
        # Module types
        module_types = ['frontend', 'backend', 'database', 'api', 'utils', 'config']
        module_type = random.choice(module_types)
        
        # Programming languages
        languages = ['Python', 'JavaScript', 'Java', 'C++', 'C#', 'Go', 'TypeScript']
        language = random.choice(languages)
        
        data.append({
            'file_id': f'file_{i+1:04d}',
            'module_type': module_type,
            'language': language,
            'lines_of_code': int(lines_of_code),
            'cyclomatic_complexity': round(cyclomatic_complexity, 2),
            'num_functions': num_functions,
            'developer_experience_years': round(developer_experience, 1),
            'code_review_score': round(code_review_score, 1),
            'test_coverage_percent': round(test_coverage, 1),
            'num_tests': num_tests,
            'num_commits': num_commits,
            'days_since_last_change': round(days_since_last_change, 1),
            'num_contributors': num_contributors,
            'file_size_kb': round(max(0.1, file_size_kb), 1),
            'file_age_days': round(file_age_days, 1),
            'num_dependencies': num_dependencies,
            'dependency_age_avg_days': round(dependency_age_avg, 1),
            'has_bug': has_bug
        })
    
    df = pd.DataFrame(data)
    return df

if __name__ == "__main__":
    # Generate dataset
    print("Generating software bug prediction dataset...")
    df = generate_bug_dataset(1000)
    
    # Save to CSV
    df.to_csv('software_bug_dataset.csv', index=False)
    print(f"Dataset saved to 'software_bug_dataset.csv'")
    print(f"Dataset shape: {df.shape}")
    print(f"Bug rate: {df['has_bug'].mean():.2%}")
    
    # Display sample data
    print("\nSample data:")
    print(df.head())
    
    print("\nDataset statistics:")
    print(df.describe())