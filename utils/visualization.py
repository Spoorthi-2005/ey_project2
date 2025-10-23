import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap

class DataVisualizer:
    def __init__(self):
        # Set the style for all plots
        plt.style.use('ggplot')  # Using 'ggplot' style which is a valid style
        sns.set_theme(style="whitegrid")  # Using whitegrid style for seaborn
        sns.set_palette('viridis')
        
        # Set default figure size and DPI
        plt.rcParams['figure.figsize'] = [10, 6]
        plt.rcParams['figure.dpi'] = 100
        plt.rcParams['axes.grid'] = True
    
    def plot_churn_distribution(self, y, title='Churn Distribution'):
        """Plot the distribution of churn vs non-churn customers
        
        Args:
            y: Target variable (pandas Series or numpy array)
            title: Plot title
            
        Returns:
            plotly figure object
        """
        import numpy as np
        import pandas as pd
        import plotly.express as px
        
        try:
            # Convert to pandas Series if it's not already
            if not isinstance(y, (pd.Series, pd.DataFrame)):
                y = pd.Series(y)
                
            # Check if we have data
            if y is None or len(y) == 0:
                raise ValueError("No data provided for churn distribution")
                
            # Get value counts
            value_counts = y.value_counts()
            
            # If we have more than 2 unique values, show top 5
            if len(value_counts) > 5:
                st.warning(f"Target variable has {len(value_counts)} unique values. Showing top 5.")
                value_counts = value_counts.nlargest(5)
                labels = [f"Class {i}" for i in value_counts.index]
            else:
                labels = ['Not Churned' if i == 0 else 'Churned' for i in value_counts.index]
            
            # Create the pie chart
            fig = px.pie(
                values=value_counts.values,
                names=labels,
                title=title,
                hole=0.5,
                color_discrete_sequence=px.colors.sequential.Viridis
            )
            fig.update_traces(
                textposition='inside', 
                textinfo='percent+label',
                hovertemplate='%{label}: %{value} (%{percent})<extra></extra>'
            )
            fig.update_layout(
                margin=dict(t=50, b=0, l=0, r=0),
                showlegend=False
            )
            
            return fig
            
        except Exception as e:
            # Return a simple error message as a plot
            fig = go.Figure()
            fig.add_annotation(
                text=f"Error generating churn distribution: {str(e)}",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=14, color="red")
            )
            fig.update_layout(
                title=title,
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=300
            )
            return fig
    
    def plot_correlation_heatmap(self, df, figsize=(12, 10), title='Feature Correlation Heatmap'):
        """Plot correlation heatmap for numerical features"""
        # Calculate correlation matrix
        corr = df.select_dtypes(include=[np.number]).corr()
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        # Create heatmap
        fig = go.Figure()
        fig.add_trace(
            go.Heatmap(
                z=corr.mask(mask),
                x=corr.columns,
                y=corr.columns,
                colorscale='Viridis',
                zmin=-1,
                zmax=1,
                colorbar=dict(title='Correlation')
            )
        )
        
        fig.update_layout(
            title=title,
            xaxis_showgrid=False,
            yaxis_showgrid=False,
            xaxis_zeroline=False,
            yaxis_zeroline=False,
            width=figsize[0]*100,
            height=figsize[1]*100,
            margin=dict(l=50, r=50, b=100, t=100, pad=4)
        )
        
        return fig
    
    def plot_feature_importance(self, importance_df, title='Feature Importance', top_n=15):
        """Plot feature importance"""
        # Sort and select top N features
        df_sorted = importance_df.sort_values('Importance', ascending=True).tail(top_n)
        
        fig = go.Figure()
        
        fig.add_trace(
            go.Bar(
                x=df_sorted['Importance'],
                y=df_sorted['Feature'],
                orientation='h',
                marker=dict(color=px.colors.sequential.Viridis)
            )
        )
        
        fig.update_layout(
            title=title,
            xaxis_title='Importance',
            yaxis_title='Features',
            height=600,
            margin=dict(l=100, r=20, t=50, b=50)
        )
        
        return fig
    
    def plot_shap_summary(self, model, X, feature_names):
        """Generate SHAP summary plot"""
        # Create SHAP explainer
        explainer = shap.Explainer(model, X)
        shap_values = explainer(X)
        
        # Create summary plot
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar", show=False)
        plt.tight_layout()
        
        return fig
    
    def plot_roc_curve(self, y_true, y_score, model_name):
        """Plot ROC curve"""
        from sklearn.metrics import roc_curve, auc
        
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        
        fig = go.Figure()
        
        # ROC curve
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode='lines',
                name=f'{model_name} (AUC = {roc_auc:.3f})',
                line=dict(color='#440154', width=2)
            )
        )
        
        # Random chance line
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Random (AUC = 0.5)',
                line=dict(color='gray', dash='dash')
            )
        )
        
        fig.update_layout(
            title=f'ROC Curve - {model_name}',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1.05]),
            legend=dict(x=0.6, y=0.1),
            width=700,
            height=600
        )
        
        return fig
    
    def plot_confusion_matrix(self, y_true, y_pred, title='Confusion Matrix'):
        """Plot confusion matrix"""
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Count', 'Normalized'))
        
        # Count heatmap
        fig.add_trace(
            go.Heatmap(
                z=cm,
                x=['Not Churn', 'Churn'],
                y=['Not Churn', 'Churn'],
                text=cm,
                texttemplate="%{text}",
                textfont={"size": 14},
                colorscale='Viridis',
                showscale=False
            ),
            row=1, col=1
        )
        
        # Normalized heatmap
        fig.add_trace(
            go.Heatmap(
                z=cm_norm,
                x=['Not Churn', 'Churn'],
                y=['Not Churn', 'Churn'],
                text=np.round(cm_norm, 2),
                texttemplate="%{text}",
                textfont={"size": 14},
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title='Proportion')
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title=title,
            width=900,
            height=400,
            margin=dict(l=50, r=50, t=80, b=50)
        )
        
        return fig
