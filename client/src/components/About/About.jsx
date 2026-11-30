import React, { useState } from "react";
import './About.css';
import AssemblyMap from '../AssemblyMap/AssemblyMap';

const About = () => {
  const [selectedLocation, setSelectedLocation] = useState(null);

  const [selectedImage, setSelectedImage] = useState(null);

  const handleLocationSelect = (location) => {
    setSelectedLocation(location);
  };

  const handleImageClick = (src, title, caption) => {
    setSelectedImage({ src, title, caption });
  };

  const closeModal = () => {
    setSelectedImage(null);
  };

  const teamMembers = [
    {
      name: "Hanayo",
      title: "Principal Investigator",
      image: "/profile/hanayo.jpg",
      description: "Leading the research and development of the Hibiki AI project."
    },
    {
      name: "Thanos",
      title: "Co-Principal Investigator",
      image: "/profile/thanos.png",
      description: "Leading the research and development of the Hibiki AI project."
    },
    {
      name: "Team Member 2",
      title: "Research Assistant",
      image: "/profile/team2.jpg",
      description: "Working on deep learning and computer vision aspects."
    },
    {
      name: "Team Member 3",
      title: "Software Engineer",
      image: "/profile/team3.jpg",
      description: "Developing the frontend and backend infrastructure."
    }
  ];

  const publications = [
    {
      title: "Hibiki AI: A Novel Approach to Human-AI Interaction",
      authors: " al.",
      year: "2024",
      link: "https://example.com/paper1"
    },
    {
      title: "Deep Learning in Human-AI Communication",
      authors: "Team Member 2 et al.",
      year: "2023",
      link: "https://example.com/paper2"
    }
  ];

  return (
    <div className="about-container">
      <div className="about-logo">
        <img src="/logo/hibiki_logo.png" alt="Hibiki AI Logo" className="about-page-logo" />
      </div>
      <div className="about-header">
        <h1>About Hibiki-AI</h1>
        <p>
          Hibiki-AI is an innovative project that combines artificial intelligence with cultural heritage,
          creating an interactive experience that bridges the past and present.
        </p>
      </div>

      <section className="about-section">
        <h2>Project Overview</h2>
        <p>
          Hibiki-AI is an innovative digital platform that brings the history of Japanese American incarceration to life through interactive storytelling. Our tool combines historical accuracy with modern technology to create an immersive learning experience that connects past and present.
        </p>

        <p>
          Through our interactive map interface, users can explore the physical locations of incarceration sites, view historical and contemporary images, and understand the profound impact of Executive Order 9066 on Japanese American communities. The platform features:
        </p>

        <ul style={{ textAlign: 'left', maxWidth: '800px', margin: '0 auto' }}>
          <li>• Interactive map navigation with detailed site information</li>
          <li>• Side-by-side historical and present-day image comparisons</li>
          <li>• Comprehensive data on incarceration sites and their current status</li>
          <li>• Educational resources and historical context</li>
          <li>• Mobile-responsive design for accessible learning anywhere</li>
        </ul>

        <p>
          <strong>Did you know?</strong> Fresno had two "assembly centers" (detention facilities) in 1942 while bigger camps were under construction.
        </p>

        <div className="map-and-images-container">
          <div className="map-section">
            <h4>Fresno "Assembly Center" Locations</h4>
            <AssemblyMap onLocationSelect={handleLocationSelect} />
          </div>
          <div className="location-images">
            {selectedLocation ? (
              <>
                <h4>{selectedLocation.name}</h4>
                <p className="location-description">{selectedLocation.description}</p>
                <div className="image-pair">
                  <figure>
                    <img 
                      src={selectedLocation.historical.src} 
                      alt={`${selectedLocation.name} in 1942`}
                      onClick={() => handleImageClick(
                        selectedLocation.historical.src,
                        selectedLocation.name,
                        selectedLocation.historical.caption
                      )}
                    />
                    <figcaption>{selectedLocation.historical.caption}</figcaption>
                  </figure>
                  <figure>
                    <img 
                      src={selectedLocation.present.src} 
                      alt={`${selectedLocation.name} today`}
                      onClick={() => handleImageClick(
                        selectedLocation.present.src,
                        selectedLocation.name,
                        selectedLocation.present.caption
                      )}
                    />
                    <figcaption>{selectedLocation.present.caption}</figcaption>
                  </figure>
                </div>
              </>
            ) : (
              <div className="empty-state">
                <p>Click on a location on the map to see more details</p>
              </div>
            )}
          </div>
        </div>

        <p>
          While Fresno State maintains extensive archives of Japanese American testimonies, including video interviews, 
          photos, and transcripts, traditional historical materials often lack interactivity. As survivors age and pass 
          away, obtaining firsthand testimonies becomes increasingly challenging, making it more difficult for future 
          generations to learn from these important historical experiences.
        </p>
        <p>
          The Japanese American Internment Testimony Interactive Q&A Project, led by Principal Investigator Dr. Hanayo Oya 
          and Co-Principal Investigator Dr. Athanasios Panagopoulos at Fresno State, aims to bridge this gap. Our project 
          develops an AI-powered interactive Q&A system to preserve and promote Japanese American internment testimonies 
          in Fresno and Central California. By leveraging artificial intelligence, we transform static historical content 
          into dynamic, interactive learning experiences, ensuring these crucial testimonies remain accessible and engaging 
          for future generations.
        </p>
      </section>

      <section className="about-section">
        <h2>Our Team</h2>
        <div className="team-grid">
          {teamMembers.map((member, index) => (
            <div key={index} className="team-member">
              <img src={member.image} alt={member.name} className="team-image" />
              <h3>{member.name}</h3>
              <p className="member-title">{member.title}</p>
              <p className="member-description">{member.description}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="about-section">
        <h2>Publications</h2>
        <div className="publications-list">
          {publications.map((pub, index) => (
            <div key={index} className="publication">
              <h3>{pub.title}</h3>
              <p>{pub.authors} ({pub.year})</p>
              <a href={pub.link} target="_blank" rel="noopener noreferrer">Read Paper</a>
            </div>
          ))}
        </div>
      </section>

      <section className="about-section">
        <h2>Presentations</h2>
        <div className="publications-list">
          <div className="publication">
            <h3>Hibiki AI: Bridging Past and Present Through Interactive AI</h3>
            <p>California State University, Fresno - Research Symposium 2024</p>
            <a href="#" target="_blank" rel="noopener noreferrer">View Presentation</a>
          </div>
          <div className="publication">
            <h3>AI-Powered Historical Education: The Hibiki Project</h3>
            <p>Digital Humanities Conference 2024</p>
            <a href="#" target="_blank" rel="noopener noreferrer">View Presentation</a>
          </div>
        </div>
      </section>

      <section className="about-section">
        <h2>Media Coverage</h2>
        <div className="publications-list">
          <div className="publication">
            <h3>Fresno State Researchers Develop AI to Preserve Japanese American History</h3>
            <p>Fresno Bee - March 2024</p>
            <a href="#" target="_blank" rel="noopener noreferrer">Read Article</a>
          </div>
          <div className="publication">
            <h3>Innovative AI Project Brings Japanese American History to Life</h3>
            <p>Central Valley Public Radio - February 2024</p>
            <a href="#" target="_blank" rel="noopener noreferrer">Listen to Interview</a>
          </div>
        </div>
      </section>

      <section className="about-section">
        <h2>Connect With Us</h2>
        <div className="social-links">
          <a href="https://github.com/AIISLab/Hibiki" target="_blank" rel="noopener noreferrer" className="social-link">
            <i className="fab fa-github"></i> GitHub
          </a>
          <a href="mailto:apanagopoulos@mail.fresnostate.edu" className="social-link">
            <i className="fas fa-envelope"></i> Contact
          </a>
        </div>
      </section>

      <section className="about-section">
        <h2>Our Partners</h2>
        <div className="logos-grid">
          <div className="logo-group">
            <a href="https://www.apanagopoulos.com" target="_blank" rel="noopener noreferrer">
              <img src="/logo/aiis_logo.png" alt="AIIS Logo" className="partner-logo" />
            </a>
            <a href="https://calearninglab.org" target="_blank" rel="noopener noreferrer">
              <img src="/logo/CA-Learning-Lab-Logo-Color.png" alt="Cal Lab Logo" className="partner-logo" />
            </a>
          </div>
          <div className="logo-group">
            <a href="https://csm.fresnostate.edu/csci/index.html" target="_blank" rel="noopener noreferrer">
              <img src="/logo/FresnoStateCS_logo.png" alt="Fresno State CS Logo" className="partner-logo" />
            </a>
            <a href="https://cah.fresnostate.edu/mcj/index.html" target="_blank" rel="noopener noreferrer">
              <img src="/logo/mcj.jpg" alt="MCJ Logo" className="partner-logo" />
            </a>
          </div>
        </div>
      </section>

      {selectedImage && (
        <div className="modal" onClick={closeModal}>
          <div className="modal-content">
            <img src={selectedImage.src} alt={selectedImage.title} />
            <div className="modal-caption">
              <h3>{selectedImage.title}</h3>
              <p>{selectedImage.caption}</p>
            </div>
            <button className="close-button" onClick={closeModal}>×</button>
          </div>
        </div>
      )}
    </div>
  );
};

export default About; 