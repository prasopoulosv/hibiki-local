import React, { useEffect, useRef } from 'react';
import { MapContainer, TileLayer, Marker, Popup, useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import './AssemblyMap.css';

// Component to handle map events
const MapEventHandler = ({ onLocationSelect }) => {
  const map = useMap();

  useEffect(() => {
    map.on('popupclose', () => {
      onLocationSelect(null);
    });

    return () => {
      map.off('popupclose');
    };
  }, [map, onLocationSelect]);

  return null;
};

const AssemblyMap = ({ onLocationSelect }) => {
  useEffect(() => {
    // Create custom SVG icon
    const customIcon = L.divIcon({
      html: `<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="16" cy="16" r="14" fill="#FF4B4B" stroke="white" stroke-width="2"/>
        <circle cx="16" cy="16" r="6" fill="white"/>
      </svg>`,
      className: 'custom-marker',
      iconSize: [32, 32],
      iconAnchor: [16, 32],
      popupAnchor: [0, -32]
    });

    // Set the custom icon as default
    L.Marker.prototype.options.icon = customIcon;
  }, []);

  // Center point between both assembly centers
  const mapCenter = [36.7853, -119.7949];
  
  // Assembly camp locations with image information
  const assemblyCamps = [
    {
      name: "Fresno \"Assembly Center\"",
      coordinates: [36.7372, -119.7897],
      description: "Located at Fresno Fairgrounds, this was one of the first assembly centers established in 1942. Held 5,120 people.",
      historical: {
        src: "/image/Fresno_Fairgrounds_then.png",
        caption: "1942"
      },
      present: {
        src: "/image/Fresno_Fairgrounds_now.png",
        caption: "Present Day"
      }
    },
    {
      name: "Pinedale \"Assembly Center\"",
      coordinates: [36.8333, -119.8000],
      description: "Located near Pinedale, this assembly center was used as a temporary detention facility. Held 4,792 people.",
      historical: {
        src: "/image/Fresno_pinedale_then.png",
        caption: "1942"
      },
      present: {
        src: "/image/Fresno_pinedale_now.png",
        caption: "Present Day"
      }
    }
  ];

  const handleMarkerClick = (camp) => {
    onLocationSelect(camp);
  };

  return (
    <div className="map-container">
      <MapContainer
        center={mapCenter}
        zoom={11}
        style={{ height: '400px', width: '100%' }}
      >
        <MapEventHandler onLocationSelect={onLocationSelect} />
        <TileLayer
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        />
        
        {/* Assembly Camp Markers */}
        {assemblyCamps.map((camp, index) => (
          <Marker 
            key={index} 
            position={camp.coordinates}
            eventHandlers={{
              click: () => handleMarkerClick(camp)
            }}
          >
            <Popup>
              <strong>{camp.name}</strong>
            </Popup>
          </Marker>
        ))}
      </MapContainer>
    </div>
  );
};

export default AssemblyMap; 