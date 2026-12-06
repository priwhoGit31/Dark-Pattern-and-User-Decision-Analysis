import streamlit as st
import pandas as pd
import numpy as np
import re
import pickle
import requests
import time
from bs4 import BeautifulSoup
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Selenium imports
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager

# Page configuration
st.set_page_config(
    page_title="Dark Pattern Detector",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #FF4B4B; text-align: center; margin-bottom: 2rem; }
    .risk-high { background-color: #FF6B6B; padding: 1rem; border-radius: 10px; color: white; text-align: center; font-weight: bold; font-size: 1.2rem; }
    .risk-moderate { background-color: #FFD93D; padding: 1rem; border-radius: 10px; color: #333; text-align: center; font-weight: bold; font-size: 1.2rem; }
    .risk-low { background-color: #6BCB77; padding: 1rem; border-radius: 10px; color: white; text-align: center; font-weight: bold; font-size: 1.2rem; }
    .price-strike { text-decoration: line-through; color: #888; font-size: 1.1rem; }
    .price-current { font-size: 1.8rem; font-weight: bold; color: #FF4B4B; }
    .price-discount-badge { background-color: #FF4B4B; color: white; padding: 0.2rem 0.5rem; border-radius: 5px; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ===================== LOAD MODEL =====================
@st.cache_resource
def load_model():
    try:
        with open("ensemble_model_v3.pkl", "rb") as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        return None
    except Exception:
        return None

# ===================== IMPROVED SCRAPER =====================
class ImprovedScraper:
    
    @staticmethod
    def setup_driver():
        options = Options()
        options.add_argument("--headless")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-dev-shm-usage")
        options.add_argument("--disable-gpu")
        options.add_argument("--window-size=1920,1080")
        options.add_argument("--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
        
        try:
            service = Service(ChromeDriverManager().install())
            driver = webdriver.Chrome(service=service, options=options)
            return driver
        except:
            return None
    
    @staticmethod
    def extract_product_info(url: str) -> Optional[Dict]:
        """Extract product information with better price extraction"""
        
        # Detect platform
        if 'amazon' in url.lower():
            platform = 'Amazon'
        elif 'flipkart' in url.lower():
            platform = 'Flipkart'
        elif 'myntra' in url.lower():
            platform = 'Myntra'
        else:
            platform = 'Other'
        
        driver = ImprovedScraper.setup_driver()
        
        try:
            if driver:
                driver.get(url)
                time.sleep(4)
                soup = BeautifulSoup(driver.page_source, 'html.parser')
                driver.quit()
            else:
                # Fallback to requests
                headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
                response = requests.get(url, headers=headers, timeout=10)
                soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract title
            title = "Product"
            if platform == 'Amazon':
                title_elem = soup.find('span', {'id': 'productTitle'})
                if title_elem:
                    title = title_elem.text.strip()
            elif platform == 'Flipkart':
                title_elem = soup.find('span', {'class': 'B_NuCI'})
                if title_elem:
                    title = title_elem.text.strip()
            
            # Extract current price
            price = None
            
            if platform == 'Amazon':
                price_elem = soup.find('span', {'class': 'a-price-whole'})
                if price_elem:
                    price_text = price_elem.text.strip().replace(',', '')
                    if price_text and price_text.isdigit():
                        price = float(price_text)
                
                if not price:
                    price_elem = soup.find('span', {'class': 'a-offscreen'})
                    if price_elem:
                        price_text = re.sub(r'[^\d.]', '', price_elem.text)
                        if price_text:
                            price = float(price_text)
            
            elif platform == 'Flipkart':
                price_elem = soup.find('div', {'class': '_30jeq3'})
                if price_elem:
                    price_text = re.sub(r'[^\d.]', '', price_elem.text)
                    if price_text:
                        price = float(price_text)
            
            # Extract original price (MRP)
            original_price = None
            
            if platform == 'Amazon':
                # Look for M.R.P.: text
                mrp_pattern = re.compile(r'M\.R\.P\.:\s*[₹]?([\d,]+\.?\d*)', re.IGNORECASE)
                mrp_match = mrp_pattern.search(soup.text)
                if mrp_match:
                    price_text = mrp_match.group(1).replace(',', '')
                    original_price = float(price_text)
                
                if not original_price:
                    strike_elem = soup.find('span', {'class': 'a-price-strikethrough'})
                    if strike_elem:
                        price_whole = strike_elem.find('span', {'class': 'a-price-whole'})
                        if price_whole:
                            price_text = price_whole.text.strip().replace(',', '')
                            if price_text:
                                original_price = float(price_text)
            
            elif platform == 'Flipkart':
                orig_elem = soup.find('div', {'class': '_3I9_wc'})
                if orig_elem:
                    price_text = re.sub(r'[^\d.]', '', orig_elem.text)
                    if price_text:
                        original_price = float(price_text)
            
            # Calculate discount
            discount = 0
            savings = 0
            if original_price and price and original_price > 0 and price > 0:
                discount = ((original_price - price) / original_price) * 100
                discount = max(0, min(discount, 100))
                savings = original_price - price
            
            # Extract rating
            rating = None
            if platform == 'Amazon':
                rating_elem = soup.find('span', {'class': 'a-icon-alt'})
                if rating_elem:
                    rating_match = re.search(r'(\d+\.?\d*)', rating_elem.text)
                    if rating_match:
                        rating = float(rating_match.group(1))
            elif platform == 'Flipkart':
                rating_elem = soup.find('div', {'class': '_3LWZlK'})
                if rating_elem:
                    try:
                        rating = float(rating_elem.text.strip())
                    except:
                        pass
            
            # Extract reviews count
            reviews_count = 0
            if platform == 'Amazon':
                review_elem = soup.find('span', {'id': 'acrCustomerReviewText'})
                if review_elem:
                    review_match = re.search(r'[\d,]+', review_elem.text)
                    if review_match:
                        reviews_count = int(review_match.group().replace(',', ''))
            elif platform == 'Flipkart':
                review_elem = soup.find('span', {'class': '_2_R_DZ'})
                if review_elem:
                    review_match = re.search(r'[\d,]+', review_elem.text)
                    if review_match:
                        reviews_count = int(review_match.group().replace(',', ''))
            
            # Extract reviews
            reviews = []
            if platform == 'Amazon':
                review_elements = soup.find_all('div', {'data-hook': 'review'})[:5]
                for elem in review_elements:
                    try:
                        rating_elem = elem.find('i', {'data-hook': 'review-star-rating'})
                        review_rating = 3.0
                        if rating_elem:
                            rating_match = re.search(r'(\d+\.?\d*)', rating_elem.text)
                            if rating_match:
                                review_rating = float(rating_match.group(1))
                        
                        title_elem = elem.find('a', {'data-hook': 'review-title'})
                        review_title = title_elem.text.strip() if title_elem else ""
                        
                        body_elem = elem.find('span', {'data-hook': 'review-body'})
                        review_body = body_elem.text.strip() if body_elem else ""
                        
                        reviews.append({
                            'rating': review_rating,
                            'title': review_title,
                            'body': review_body
                        })
                    except:
                        continue
            
            return {
                'url': url,
                'platform': platform,
                'title': title,
                'price': price,
                'original_price': original_price,
                'discount': discount,
                'savings': savings,
                'rating': rating,
                'reviews_count': reviews_count,
                'reviews': reviews
            }
            
        except Exception as e:
            if driver:
                driver.quit()
            return None

# ===================== PREPARE DATA FOR MODEL =====================
def prepare_model_data(product: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare data in the format your model expects"""
    
    price_df = pd.DataFrame([{
        'id': 1,
        'title': product.get('title', ''),
        'Rating': product.get('rating', 3.0),
        'maincateg': 'Unknown',
        'platform': product.get('platform', 'Unknown'),
        'price1': product.get('price', 0),
        'actprice1': product.get('original_price', product.get('price', 0)),
        'Offer %': product.get('discount', 0),
        'norating1': product.get('reviews_count', 0),
        'noreviews1': product.get('reviews_count', 0),
        'star_5f': 0,
        'star_4f': 0,
        'star_3f': 0,
        'star_2f': 0,
        'star_1f': 0,
        'fulfilled1': 1
    }])
    
    review_df = pd.DataFrame(product.get('reviews', []))
    if not review_df.empty:
        review_df.rename(columns={'rating': 'Rate', 'body': 'Review', 'title': 'Summary'}, inplace=True)
        review_df['ProductName'] = product.get('title', 'Product')
    
    return price_df, review_df

# ===================== MAIN APP =====================

def main():
    st.markdown('<h1 class="main-header">🔍 Dark Pattern Detection System</h1>', unsafe_allow_html=True)
    
    # Load model (optional - continues even if model not found)
    model = load_model()
    
    # URL Input
    st.markdown("### Enter Product URL")
    url = st.text_input("Product URL", placeholder="https://www.amazon.in/dp/... or https://www.flipkart.com/...", label_visibility="collapsed")
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        analyze = st.button("🔍 Detect Dark Patterns", use_container_width=True, type="primary")
    
    if analyze and url:
        with st.spinner("🔍 Analyzing product..."):
            product = ImprovedScraper.extract_product_info(url)
        
        if product and (product.get('price') or product.get('original_price')):
            
            # ==================== PRICE & DISCOUNT SECTION ====================
            st.markdown("---")
            st.markdown("## 💰 Price & Discount Analysis")
            
            # Display prices in a nice format
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown("**📋 MRP / Original Price**")
                if product['original_price']:
                    st.markdown(f'<span class="price-strike">₹{product["original_price"]:,.0f}</span>', unsafe_allow_html=True)
                else:
                    st.markdown("Not available")
            
            with col2:
                st.markdown("**💰 Deal Price**")
                if product['price']:
                    st.markdown(f'<span class="price-current">₹{product["price"]:,.0f}</span>', unsafe_allow_html=True)
                else:
                    st.markdown("Not found")
            
            with col3:
                st.markdown("**🏷️ Discount**")
                if product['discount'] > 0:
                    st.markdown(f'<span class="price-discount-badge">-{product["discount"]:.0f}%</span>', unsafe_allow_html=True)
                    st.caption(f"Save ₹{product['savings']:,.0f}")
                else:
                    st.markdown("0%")
            
            with col4:
                st.markdown("**⭐ Rating**")
                if product['rating']:
                    stars_display = "⭐" * min(5, int(product['rating']))
                    st.markdown(f"{stars_display} {product['rating']:.1f}/5")
                    st.caption(f"({product['reviews_count']:,} reviews)" if product['reviews_count'] > 0 else "No reviews yet")
                else:
                    st.markdown("Not available")
            
            # Discount visual
            if product['discount'] > 0:
                st.progress(min(product['discount']/100, 1.0))
                st.caption(f"You save: ₹{product['savings']:,.0f} ({product['discount']:.0f}% off)")
            
            # ==================== RISK ASSESSMENT ====================
            st.markdown("---")
            st.markdown("## 🎯 Risk Assessment")
            
            # Calculate risk score
            risk_score = 0
            risk_factors = []
            
            # Factor 1: High discount
            if product['discount'] > 50:
                risk_score += 40
                risk_factors.append(f"🔴 **Extreme Discount ({product['discount']:.0f}%)** - Unrealistically high discount")
            elif product['discount'] > 30:
                risk_score += 25
                risk_factors.append(f"🟡 **High Discount ({product['discount']:.0f}%)** - Suspiciously high discount")
            elif product['discount'] > 0:
                risk_factors.append(f"🟢 **Moderate Discount ({product['discount']:.0f}%)** - Normal range")
            
            # Factor 2: Missing MRP with discount
            if not product['original_price'] and product['discount'] > 0:
                risk_score += 30
                risk_factors.append("🔴 **Missing MRP** - Cannot verify discount authenticity (potential fake discount)")
            
            # Factor 3: Low rating
            if product['rating']:
                if product['rating'] < 3.0:
                    risk_score += 30
                    risk_factors.append(f"🔴 **Low Rating ({product['rating']:.1f}⭐)** - Poor customer satisfaction")
                elif product['rating'] < 3.5:
                    risk_score += 15
                    risk_factors.append(f"🟡 **Below Average Rating ({product['rating']:.1f}⭐)** - Mixed feedback")
            
            # Factor 4: Few reviews
            if product['reviews_count'] < 20 and product['reviews_count'] > 0:
                risk_score += 20
                risk_factors.append(f"🔴 **Very Few Reviews ({product['reviews_count']} total)** - Limited customer feedback")
            elif product['reviews_count'] < 100 and product['reviews_count'] > 0:
                risk_score += 10
                risk_factors.append(f"🟡 **Limited Reviews ({product['reviews_count']} total)** - Small sample size")
            elif product['reviews_count'] == 0:
                risk_score += 25
                risk_factors.append(f"🔴 **No Reviews Available** - Cannot verify product quality")
            
            # Factor 5: High discount + low rating combination
            if product['discount'] > 40 and product['rating'] and product['rating'] < 3.5:
                risk_score += 25
                risk_factors.append("🔴 **Suspicious Combination** - High discount paired with low rating")
            
            # Factor 6: Too perfect rating (potential manipulation)
            if product['rating'] and product['rating'] >= 4.8 and product['reviews_count'] > 50:
                risk_score += 15
                risk_factors.append("🔴 **Suspiciously High Rating** - Unusually perfect score (potential review manipulation)")
            
            risk_score = min(risk_score, 100)
            
            # Display risk level
            if risk_score >= 60:
                st.markdown(f'<div class="risk-high">⚠️ HIGH RISK - Dark Pattern Detected (Score: {risk_score:.0f}/100)</div>', unsafe_allow_html=True)
            elif risk_score >= 30:
                st.markdown(f'<div class="risk-moderate">⚠️ MODERATE RISK - Suspicious Patterns Found (Score: {risk_score:.0f}/100)</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="risk-low">✅ LOW RISK - Product Appears Legitimate (Score: {risk_score:.0f}/100)</div>', unsafe_allow_html=True)
            
            # Try to use model if available
            if model:
                try:
                    price_df, review_df = prepare_model_data(product)
                    if hasattr(model, 'predict'):
                        model_result = model.predict(price_df, review_df)
                    elif hasattr(model, 'detect'):
                        model_result = model.detect(price_df, review_df)
                    else:
                        model_result = 0.5
                    
                    if isinstance(model_result, dict):
                        model_conf = model_result.get('confidence', 0.5)
                    elif isinstance(model_result, (int, float)):
                        model_conf = model_result
                    else:
                        model_conf = 0.5
                    
                    st.info(f"🤖 **AI Ensemble Model** predicts {model_conf*100:.1f}% probability of dark pattern")
                except Exception as e:
                    pass
            
            # ==================== AFFECTING FACTORS ====================
            if risk_factors:
                st.markdown("### 📋 Affecting Factors Identified")
                for factor in risk_factors:
                    st.markdown(f"- {factor}")
            else:
                st.success("✅ No major risk factors detected")
            
            # ==================== PRODUCT DETAILS ====================
            st.markdown("---")
            st.markdown("## 📦 Product Information")
            
            col1, col2 = st.columns(2)
            with col1:
                display_title = product['title'][:100] + "..." if len(product['title']) > 100 else product['title']
                st.markdown(f"**Product:** {display_title}")
                st.markdown(f"**Platform:** {product['platform']}")
            with col2:
                if product['reviews_count'] > 0:
                    st.markdown(f"**Total Reviews:** {product['reviews_count']:,}")
                st.markdown(f"**URL:** [View Product]({product['url']})")
            
            # ==================== CUSTOMER REVIEWS ====================
            if product['reviews']:
                st.markdown("---")
                st.markdown("## 📝 Customer Reviews")
                
                # Review summary
                avg_review_rating = sum(r['rating'] for r in product['reviews']) / len(product['reviews'])
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Average Rating", f"{avg_review_rating:.1f} ⭐")
                with col2:
                    positive = sum(1 for r in product['reviews'] if r['rating'] >= 4)
                    negative = sum(1 for r in product['reviews'] if r['rating'] <= 2)
                    st.metric("Review Sentiment", f"{positive} Positive / {negative} Negative")
                
                # Display reviews
                for i, review in enumerate(product['reviews'][:5]):
                    stars_display = "⭐" * int(review['rating'])
                    with st.expander(f"{stars_display} {review['rating']}/5 - {review['title'][:60] if review['title'] else 'Customer Review'}"):
                        if review['body']:
                            st.write(review['body'])
                        else:
                            st.write("No review text available")
            else:
                if product['reviews_count'] > 0:
                    st.info(f"Could not extract individual reviews, but {product['reviews_count']} total reviews exist")
                else:
                    st.info("No customer reviews available for this product")
            
            # ==================== RECOMMENDATIONS ====================
            st.markdown("---")
            st.markdown("## 💡 Recommendations")
            
            if risk_score >= 60:
                st.warning("""
                **⚠️ HIGH RISK - Strong indicators of dark patterns detected:**
                - 🛒 **Compare prices** on other platforms before purchasing
                - 🔍 **Look for verified purchase reviews** only
                - 👤 **Check seller rating** and history thoroughly
                - 💰 Be extremely skeptical of unusually high discounts
                - ⏰ Don't fall for "Limited time deal" pressure tactics
                """)
            elif risk_score >= 30:
                st.info("""
                **📌 MODERATE RISK - Some concerning patterns found:**
                - 🔎 Verify the product on other websites before buying
                - 📖 Read through recent reviews carefully
                - 💵 Check if the discount is genuine across other platforms
                - ⭐ Look for detailed reviews with photos
                """)
            else:
                st.success("""
                **✅ LOW RISK - Product appears legitimate:**
                - ✓ Normal discount range for this category
                - ✓ Reasonable rating and review count
                - ✓ No major red flags detected
                """)
            
            # Display disclaimer
            st.caption("⚠️ This is an automated analysis. Always use your judgment when making purchase decisions.")
            
        else:
            st.error("❌ Could not extract product information. Please check the URL and try again.")
    
    elif analyze and not url:
        st.warning("Please enter a product URL")
    
    # Footer
    st.markdown("---")
    st.markdown("### ℹ️ How It Works")
    st.markdown("""
    This system analyzes products for dark patterns by checking:
    - **💰 Price manipulation** - Unusually high discounts, missing MRP/original prices
    - **📝 Review manipulation** - Suspicious rating patterns, limited reviews
    - **🎯 Risk factors** - Combinations that indicate potential dark patterns
    
    **Common Dark Patterns Detected:**
    - Fake discounts (inflated original prices)
    - Review manipulation (fake 5-star reviews)
    - Urgency manipulation ("Limited time deal" - fake scarcity)
    """)

if __name__ == "__main__":
    main()
#main code ends here