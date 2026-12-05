#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 13:21:11 2026

@author: wenkangng
"""

import numpy as np
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns




ticker = ["XLK","XLF","XLV","XLP","XLE","XLU"]  #STOCK CHOOSE

portfolio = yf.download(ticker, start="2010-01-02", end="2025-01-02",interval="1wk")["Close"]

log_return = np.log(portfolio / portfolio.shift(1)).dropna()
target_weights = np.ones(len(ticker))/(len(ticker))


mu = log_return.mean()*52
mu = mu.tolist()
std = log_return.std()*np.sqrt(52)
std = std.tolist()
corr =  log_return.corr().fillna(0)
intial_fund = 100000
risk_f =0.03


CAGR_l = []
ROI_l = []
VaR_alpha_l = []
max_draw_l= []
sharpe_l= []

def GBM_asset(portfolio):
    S0 = portfolio.iloc[0].to_numpy()       # Initial stock price
    GBM_price = np.zeros((len(portfolio),len(S0)))
    log_return = np.log(portfolio/portfolio.shift(1))
    
    corr = log_return.corr()
    
    mu = log_return.mean().to_numpy()*52
    std = log_return.std().to_numpy()*np.sqrt(52)
        
    L = np.linalg.cholesky(corr)
    n_assets = len(portfolio.columns)
    T = len(portfolio)
    dt = 1 / 52
    t = np.arange(1, T + 1) * dt    # Chronological time grid in years
    
    
    Z = np.random.standard_normal((T,n_assets)) # Standard normal increments
    
    
    # Introduce correlation
    Z_corr = Z @ L.T * np.sqrt(dt) 
        
    #W =  np.cumsum(Z_corr, axis=0)
    W = np.cumsum(Z_corr,axis=0) 
    
    # GBM formula
    for i in range(0,T):
    
        portfolio_GBM = S0 * np.exp((mu - 0.5 * std**2) * t[i] + std * W[i] )
    
        GBM_price[i]=portfolio_GBM
    
    
    df_GBM = pd.DataFrame(GBM_price,columns=portfolio.columns,index =portfolio.index ).fillna(1.0)
    corr_GBM = df_GBM.pct_change().corr()
    corr_GBM = corr_GBM.fillna(0)
    
    return df_GBM,corr_GBM



def rebalance_with_threshold(
    current_weights,
    target_weights,
    threshold=0.05):

    deviation = current_weights - target_weights

    new_weights = current_weights.copy()

    # Identify stocks outside tolerance
    for i in range(len(current_weights)):

        if deviation[i] > threshold:
            new_weights[i] = target_weights[i]

        elif deviation[i] < -threshold:
            new_weights[i] = target_weights[i]

    # Normalize weights after adjustments
    new_weights = new_weights / np.sum(new_weights)
    
    if abs(new_weights.sum() - 1.0) > 0.01:
        raise ValueError("New weights do not sum to 1")

    return new_weights

def lump_sum(intial_fund,target_weights,portfolio):
    
    fund = [intial_fund]
    weights = [target_weights]
    shs =[fund[0]*weights[-1]/portfolio.iloc[0].to_list()]
    
    
    for i in range(0,len((portfolio))) :
        price = portfolio.iloc[i].to_numpy()
        current_value = (shs[-1]@price)
        current_weights = shs[-1]*price /current_value
        
        new_weights = rebalance_with_threshold(current_weights,
                                             target_weights,threshold=0.05)
        if i>1 :                                       
            shs_change = ((new_weights - current_weights) * current_value
                              / price)
            new_shs = shs[-1]+shs_change
            weights.append(new_weights)
            fund.append(current_value)
            shs.append(new_shs)  

 
    
    return fund


#############################################################
#____________________  Result ___________________________####


def monte_carlo_correlated(n_of_monte_carlo):
    for i in range(1,n_of_monte_carlo):
        
        print(f"Running {i+1} times of simulation")
    
        df_GBM,corr_GBM = GBM_asset(portfolio)
        # Lump Sum
        fund =  lump_sum(intial_fund,target_weights,df_GBM)
             
         
        expected_return_my_portofolio = pd.Series(fund).pct_change().mean()*52
        std_my_portfolio = np.std(pd.Series(fund).pct_change())*np.sqrt(52)
        
        time = len(fund)/52
        CAGR = ((fund[-1]/fund[0])**(1/time)-1)*100
        ROI = (fund[-1]-fund[0])/fund[0] * 100
        alpha = 0.1
        z = stats.norm.ppf(1 - alpha / 2)
        VaR_alpha = std_my_portfolio*z*100
        
        sharpe = (expected_return_my_portofolio-risk_f)/std_my_portfolio
        
        
        peak = pd.Series(fund).cummax()
        drawdowns = (fund - peak) / peak
        drawdowns = drawdowns *100
        max_drawdowns_series = drawdowns.min()
        
        CAGR_l.append(CAGR)
        ROI_l.append(ROI)
        VaR_alpha_l.append(VaR_alpha)
        max_draw_l.append(max_drawdowns_series)
        sharpe_l.append(sharpe)
        
           
        
    
    summary_df = pd.DataFrame({
    'CAGR': CAGR_l,
    'ROI': ROI_l,
    'VaR_Alpha': VaR_alpha_l,
    # Option A: If max_drawdowns_series had multiple columns, take the absolute worst max drawdown
    'Max_Drawdown': [s.min() if isinstance(s, pd.Series) else s for s in max_draw_l],
    'Sharpe_Ratio': sharpe_l
    })
    

    
    # Creates a scatter plot showing relationship, surrounded by individual histograms
    plot1 = sns.jointplot(
    data=summary_df, 
    x='CAGR', 
    y='Sharpe_Ratio', 
    kind='reg', # Adds a linear regression line to show the trend
    color='purple',
    height=5
    )
    
    plot2 = sns.jointplot(
    data=summary_df, 
    x='ROI', 
    y='Max_Drawdown', 
    kind='reg', # Adds a linear regression line to show the trend
    color='red',
    height=5
    )   
    plot1.ax_joint.set_title('CAGR vs Sharpe Ratio', pad=70)
    plot2.ax_joint.set_title('ROI vs Max_Drawdown', pad=70)

    plt.show()
    
    print("")
    print(f"Time: {time:2f} years")
    print(f"Expexted CAGR : {summary_df['CAGR'].median():.2f}%")
    
    print(f"Expexted Sharpe Ratio  : {summary_df['Sharpe_Ratio'].median():.2f}")
    
    print(f"Expexted VaR_90 : {summary_df['VaR_Alpha'].median():.2f}%")
    print(f"Expexted ROI : {summary_df['ROI'].median():.2f}%")
    
    print("")
    print("_____________   Summary of lump sum   _____________")
    print(summary_df.describe())
    print("")
    
    return summary_df

summary_df = monte_carlo_correlated(10000)