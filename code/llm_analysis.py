"""
Exploring Large Language Models - Data Analysis & Visualization
This script analyzes LLM statistics and creates visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class LLMAnalyzer:
    """Analyze and visualize Large Language Models data"""
    
    def __init__(self):
        self.models_data = self.prepare_models_data()
        self.applications_data = self.prepare_applications_data()
        self.timeline_data = self.prepare_timeline_data()
    
    def prepare_models_data(self):
        """Prepare data about popular LLMs"""
        models = {
            'Model': ['GPT-4', 'GPT-3.5', 'Gemini', 'Claude 2', 'Llama 2', 'PaLM', 'LLaMA', 'Falcon'],
            'Parameters (Billions)': [1760, 175, 540, 100, 70, 540, 65, 180],
            'Release Year': [2023, 2020, 2023, 2023, 2023, 2022, 2023, 2023],
            'Open Source': [False, False, False, False, True, False, True, True],
            'Multimodal': [True, False, True, False, False, False, False, False]
        }
        return pd.DataFrame(models)
    
    def prepare_applications_data(self):
        """Prepare data about LLM applications across industries"""
        applications = {
            'Industry': ['Healthcare', 'Finance', 'Education', 'Technology', 
                        'Customer Service', 'Content Creation', 'Legal', 'Research'],
            'Usage Count': [85, 78, 92, 95, 88, 81, 72, 76],
            'Growth Rate (%)': [45, 38, 52, 48, 55, 60, 35, 42]
        }
        return pd.DataFrame(applications)
    
    def prepare_timeline_data(self):
        """Prepare historical development timeline"""
        timeline = {
            'Year': [2012, 2015, 2017, 2018, 2020, 2021, 2022, 2023],
            'Phase': ['RNN Era', 'Embeddings', 'Transformer', 'BERT/GPT-1', 
                     'GPT-3', 'Scaling', 'Multimodal', 'Advanced'],
            'Model Count': [5, 15, 25, 40, 50, 65, 85, 120],
            'Parameters (B)': [0.5, 2, 5, 15, 175, 280, 540, 1760]
        }
        return pd.DataFrame(timeline)
    
    def analyze_models(self):
        """Analyze LLM statistics"""
        print("\n" + "="*60)
        print("LARGE LANGUAGE MODELS - STATISTICAL ANALYSIS")
        print("="*60)
        
        print("\n1. MODEL STATISTICS:")
        print(f"   Total Models Analyzed: {len(self.models_data)}")
        print(f"   Average Parameters: {self.models_data['Parameters (Billions)'].mean():.2f}B")
        print(f"   Median Parameters: {self.models_data['Parameters (Billions)'].median():.2f}B")
        print(f"   Max Parameters: {self.models_data['Parameters (Billions)'].max():.2f}B")
        
        print("\n2. OPEN SOURCE vs PROPRIETARY:")
        open_source = self.models_data['Open Source'].sum()
        proprietary = len(self.models_data) - open_source
        print(f"   Open Source Models: {open_source} ({open_source/len(self.models_data)*100:.1f}%)")
        print(f"   Proprietary Models: {proprietary} ({proprietary/len(self.models_data)*100:.1f}%)")
        
        print("\n3. MULTIMODAL CAPABILITIES:")
        multimodal = self.models_data['Multimodal'].sum()
        print(f"   Multimodal Models: {multimodal} ({multimodal/len(self.models_data)*100:.1f}%)")
        
        print("\n4. TOP MODELS BY PARAMETERS:")
        top_models = self.models_data.nlargest(3, 'Parameters (Billions)')
        for idx, row in top_models.iterrows():
            print(f"   {row['Model']}: {row['Parameters (Billions)']:.0f}B parameters")
    
    def analyze_applications(self):
        """Analyze LLM application statistics"""
        print("\n" + "="*60)
        print("LLM APPLICATIONS ANALYSIS")
        print("="*60)
        
        print("\n1. INDUSTRY STATISTICS:")
        print(f"   Industries Analyzed: {len(self.applications_data)}")
        print(f"   Average Usage Score: {self.applications_data['Usage Count'].mean():.2f}")
        print(f"   Average Growth Rate: {self.applications_data['Growth Rate (%)'].mean():.2f}%")
        
        print("\n2. TOP GROWING INDUSTRIES:")
        top_growth = self.applications_data.nlargest(3, 'Growth Rate (%)')
        for idx, row in top_growth.iterrows():
            print(f"   {row['Industry']}: {row['Growth Rate (%)']:.1f}% growth")
        
        print("\n3. HIGHEST USAGE INDUSTRIES:")
        top_usage = self.applications_data.nlargest(3, 'Usage Count')
        for idx, row in top_usage.iterrows():
            print(f"   {row['Industry']}: {row['Usage Count']} usage score")
    
    def analyze_timeline(self):
        """Analyze historical progression"""
        print("\n" + "="*60)
        print("HISTORICAL TIMELINE ANALYSIS")
        print("="*60)
        
        print("\n1. DEVELOPMENT PHASES:")
        for idx, row in self.timeline_data.iterrows():
            print(f"   {row['Year']}: {row['Phase']}")
            print(f"      - Models: {row['Model Count']} | Max Parameters: {row['Parameters (B)']:.0f}B")
        
        print("\n2. GROWTH METRICS:")
        model_growth = self.timeline_data['Model Count'].iloc[-1] - self.timeline_data['Model Count'].iloc[0]
        param_growth = self.timeline_data['Parameters (B)'].iloc[-1] / self.timeline_data['Parameters (B)'].iloc[0]
        
        print(f"   Model Count Growth: {model_growth} ({model_growth/self.timeline_data['Model Count'].iloc[0]*100:.0f}% increase)")
        print(f"   Parameter Scale Growth: {param_growth:.0f}x")
    
    def plot_models_comparison(self):
        """Create visualization comparing models"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Parameters comparison
        ax1 = axes[0, 0]
        colors = ['#FF6B6B' if not x else '#4ECDC4' for x in self.models_data['Open Source']]
        ax1.barh(self.models_data['Model'], self.models_data['Parameters (Billions)'], color=colors)
        ax1.set_xlabel('Parameters (Billions)')
        ax1.set_title('LLM Model Sizes Comparison')
        ax1.invert_yaxis()
        
        # Plot 2: Release year
        ax2 = axes[0, 1]
        release_counts = self.models_data['Release Year'].value_counts().sort_index()
        ax2.bar(release_counts.index, release_counts.values, color='#95E1D3')
        ax2.set_xlabel('Release Year')
        ax2.set_ylabel('Number of Models')
        ax2.set_title('Models Released by Year')
        ax2.grid(axis='y', alpha=0.3)
        
        # Plot 3: Open Source vs Proprietary
        ax3 = axes[1, 0]
        open_counts = self.models_data['Open Source'].value_counts()
        labels = ['Proprietary', 'Open Source']
        colors_pie = ['#FF6B6B', '#4ECDC4']
        ax3.pie([open_counts[False], open_counts[True]], labels=labels, autopct='%1.1f%%',
               colors=colors_pie, startangle=90)
        ax3.set_title('Model Type Distribution')
        
        # Plot 4: Multimodal capabilities
        ax4 = axes[1, 1]
        multimodal_counts = self.models_data['Multimodal'].value_counts()
        labels_modal = ['Unimodal', 'Multimodal']
        ax4.pie([multimodal_counts[False], multimodal_counts[True]], labels=labels_modal, 
               autopct='%1.1f%%', colors=['#F7DC6F', '#BB8FCE'], startangle=90)
        ax4.set_title('Modal Capabilities Distribution')
        
        plt.tight_layout()
        plt.savefig('models_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: models_comparison.png")
        plt.show()
    
    def plot_applications(self):
        """Visualize application data"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Usage count by industry
        ax1 = axes[0]
        sorted_data = self.applications_data.sort_values('Usage Count')
        ax1.barh(sorted_data['Industry'], sorted_data['Usage Count'], color='#3498DB')
        ax1.set_xlabel('Usage Score')
        ax1.set_title('LLM Usage Across Industries')
        ax1.invert_yaxis()
        
        # Plot 2: Growth rates
        ax2 = axes[1]
        sorted_growth = self.applications_data.sort_values('Growth Rate (%)')
        ax2.barh(sorted_growth['Industry'], sorted_growth['Growth Rate (%)'], color='#E74C3C')
        ax2.set_xlabel('Growth Rate (%)')
        ax2.set_title('Industry Growth Rates')
        ax2.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('applications_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: applications_analysis.png")
        plt.show()
    
    def plot_timeline(self):
        """Visualize historical timeline"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Model count over time
        ax1 = axes[0]
        ax1.plot(self.timeline_data['Year'], self.timeline_data['Model Count'], 
                marker='o', linewidth=2, markersize=8, color='#2ECC71')
        ax1.fill_between(self.timeline_data['Year'], self.timeline_data['Model Count'], alpha=0.3, color='#2ECC71')
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Number of Models')
        ax1.set_title('Growth in LLM Development')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Parameter scaling (log scale)
        ax2 = axes[1]
        ax2.semilogy(self.timeline_data['Year'], self.timeline_data['Parameters (B)'], 
                    marker='s', linewidth=2, markersize=8, color='#E67E22')
        ax2.fill_between(self.timeline_data['Year'], self.timeline_data['Parameters (B)'], 
                        alpha=0.3, color='#E67E22')
        ax2.set_xlabel('Year')
        ax2.set_ylabel('Parameters (Billions)')
        ax2.set_title('Exponential Parameter Growth (Log Scale)')
        ax2.grid(True, alpha=0.3, which='both')
        
        plt.tight_layout()
        plt.savefig('timeline_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: timeline_analysis.png")
        plt.show()
    
    def generate_report(self):
        """Generate text report"""
        report = f"""
================================================================================
              LARGE LANGUAGE MODELS - COMPREHENSIVE ANALYSIS REPORT
================================================================================
Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Author: Shubham Shivane

1. EXECUTIVE SUMMARY
{'-'*80}
This analysis explores the landscape of Large Language Models (LLMs), including
their evolution, characteristics, applications, and future potential.

2. KEY FINDINGS
{'-'*80}

A. MODEL LANDSCAPE:
   • Total Models Analyzed: {len(self.models_data)}
   • Parameter Range: {self.models_data['Parameters (Billions)'].min():.0f}B - {self.models_data['Parameters (Billions)'].max():.0f}B
   • Average Model Size: {self.models_data['Parameters (Billions)'].mean():.0f}B
   • Open Source Models: {self.models_data['Open Source'].sum()} ({self.models_data['Open Source'].sum()/len(self.models_data)*100:.0f}%)
   • Multimodal Models: {self.models_data['Multimodal'].sum()} ({self.models_data['Multimodal'].sum()/len(self.models_data)*100:.0f}%)

B. APPLICATION LANDSCAPE:
   • Industries Analyzed: {len(self.applications_data)}
   • Average Usage Score: {self.applications_data['Usage Count'].mean():.0f}
   • Average Growth Rate: {self.applications_data['Growth Rate (%)'].mean():.1f}%
   • Highest Growth Industry: {self.applications_data.loc[self.applications_data['Growth Rate (%)'].idxmax(), 'Industry']} ({self.applications_data['Growth Rate (%)'].max():.1f}%)

C. HISTORICAL TRENDS:
   • Analysis Period: {self.timeline_data['Year'].min():.0f} - {self.timeline_data['Year'].max():.0f}
   • Model Count Growth: {self.timeline_data['Model Count'].iloc[-1] - self.timeline_data['Model Count'].iloc[0]}
   • Parameter Scaling: {self.timeline_data['Parameters (B)'].iloc[-1] / self.timeline_data['Parameters (B)'].iloc[0]:.0f}x increase

3. CONCLUSIONS
{'-'*80}
The analysis reveals a rapidly evolving landscape of LLMs with:
• Exponential growth in model complexity and scale
• Increasing adoption across diverse industries
• Balance between open-source and proprietary solutions
• Trend towards multimodal capabilities

4. RECOMMENDATIONS
{'-'*80}
• Monitor ongoing parameter scaling trends
• Track industry-specific LLM applications
• Evaluate open-source vs. proprietary trade-offs
• Stay updated with emerging multimodal capabilities

================================================================================
"""
        return report
    
    def run_full_analysis(self):
        """Run complete analysis"""
        print("\n" + "="*80)
        print("STARTING COMPREHENSIVE LLM ANALYSIS")
        print("="*80)
        
        # Run analyses
        self.analyze_models()
        self.analyze_applications()
        self.analyze_timeline()
        
        # Generate visualizations
        print("\n" + "="*80)
        print("GENERATING VISUALIZATIONS")
        print("="*80)
        self.plot_models_comparison()
        self.plot_applications()
        self.plot_timeline()
        
        # Generate report
        print("\n" + "="*80)
        print("GENERATING REPORT")
        print("="*80)
        report = self.generate_report()
        print(report)
        
        # Save report
        with open('LLM_Analysis_Report.txt', 'w') as f:
            f.write(report)
        print("✓ Saved: LLM_Analysis_Report.txt")
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE!")
        print("="*80)
        print("\nGenerated Files:")
        print("  1. models_comparison.png - Comparative analysis of LLM models")
        print("  2. applications_analysis.png - Industry applications visualization")
        print("  3. timeline_analysis.png - Historical development timeline")
        print("  4. LLM_Analysis_Report.txt - Comprehensive text report")
        print("\n" + "="*80 + "\n")


def main():
    """Main execution"""
    analyzer = LLMAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
