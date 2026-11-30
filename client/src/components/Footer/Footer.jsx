import React from 'react';
import './Footer.css';

const Footer = () => {
  return (
    <footer className="py-2 mt-auto">
      <div className="footer-content">
        <div className="footer-left">
          <div className="connect-section">
            <h3>Connect With Us</h3>
            <div className="social-links">
              <a href="https://github.com/AIISLab/Hibiki" target="_blank" rel="noopener noreferrer" className="social-link">
                <i className="fab fa-github"></i> GitHub
              </a>
              <a href="mailto:apanagopoulos@mail.fresnostate.edu" className="social-link">
                <i className="fas fa-envelope"></i> Contact
              </a>
            </div>
          </div>
        </div>
        <div className="footer-right">
          <div className="footer-logos">
            <a href="https://www.apanagopoulos.com" target="_blank" rel="noopener noreferrer">
              <img src="/logo/aiis_logo.png" alt="AIIS Logo" className="footer-logo" />
            </a>
            <a href="https://calearninglab.org" target="_blank" rel="noopener noreferrer">
              <img src="/logo/CA-Learning-Lab-Logo-Color.png" alt="CA Learning Lab Logo" className="footer-logo" />
            </a>
            <a href="https://csm.fresnostate.edu/csci/index.html" target="_blank" rel="noopener noreferrer">
              <img src="/logo/FresnoStateCS_logo.png" alt="Fresno State CS Logo" className="footer-logo fresno-logo" />
            </a>
            <a href="https://cah.fresnostate.edu/mcj/index.html" target="_blank" rel="noopener noreferrer">
              <img src="/logo/mcj.jpg" alt="MCJ Logo" className="footer-logo mcj-logo" />
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
};

export default Footer;